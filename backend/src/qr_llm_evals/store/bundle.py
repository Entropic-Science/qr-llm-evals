"""The frozen study directory and its downloadable bundle (spec §4.5, D-11, D-12, R-6).

:func:`write_frozen_study` lays down the files every bundle starts with::

    study.json        {"study_id", "config_hash", "frozen_at", "config": <StudyConfig>}
    prereg.md         the rendered pre-registration (LF bytes)
    prereg.sha256     sha256 of those bytes, ``sha256sum`` format
    expectations.md   the researchers' frozen expectations text
    LICENSE-data      CC BY 4.0 (D-12)
    README.md         how to verify the hashes and re-run the analysis

:func:`iter_bundle` streams ``<study_id>.tar.zst`` of the whole study tree.
:func:`bundle_state` names what a bundle of a study would hold now; the API
keeps built bundles by that name (``qr_llm_evals.api.bundles``), so that a
study is compressed once for each state it has.
Every ``.json`` / ``.jsonl`` file passes through
:func:`strip_provider_metadata` on the way out (R-6): provider header dumps
and provider-side request ids never leave the box. The harness's own
``request_id`` (``<run_id>:<sample_ref>``) is *not* provider metadata and is kept -
it is the join key between generations and Tier 0 records.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import tarfile
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import zstandard

from qr_llm_evals.hashing import normalize_lf, text_sha256
from qr_llm_evals.models.schema import (
    RETIRED_CONDITIONING_KEYS,
    RETIRED_CONDITIONING_MODE,
    RETIREMENT_MESSAGE,
    StudyConfig,
    canonical_json,
    config_hash,
)
from qr_llm_evals.store.artifacts import read_json, write_json, write_text
from qr_llm_evals.store.paths import TOKEN_FRAMES_NAME, DataRoot, StudyDir

BUNDLE_SCHEMA_VERSION = 1
ZSTD_LEVEL = 10

#: Keys stripped (recursively) from exported JSON/JSONL, after normalising the
#: key to lower-case with ``-`` -> ``_``. Provider header dumps, provider
#: request ids and the server-only fields of ``run.json`` (the launching
#: account and key, the hash of the host token, which keys the run held;
#: ``schema.SERVER_ONLY_RUN_FIELDS``, and a test compares the two); nothing
#: the analysis needs.
STRIPPED_KEYS: frozenset[str] = frozenset(
    {
        "headers",
        "request_headers",
        "response_headers",
        "provider_headers",
        "raw_headers",
        "header_dump",
        "provider_request_id",
        "x_request_id",
        "cf_ray",
        "openai_organization",
        "openai_processing_ms",
        "openai_version",
        "anthropic_organization_id",
        "anthropic_request_id",
        "request_id_header",
        "owner_id",
        "key_name",
        "host_token_hash",
        "keys_present",
    }
)
#: Header-shaped keys (``x-…``) are stripped wherever they appear.
STRIPPED_PREFIXES: tuple[str, ...] = ("x_",)
#: JSONL members are written to the archive in blocks of about this size.
_WRITE_BLOCK = 1 << 20
#: Files never exported: the rebuildable index, temp files, lock files, quarantine.
_SKIP_SUFFIXES = {".tmp", ".lock", ".sqlite", ".sqlite-wal", ".sqlite-shm"}
#: What a slim bundle leaves out: the token records of every reply and the logs Inspect
#: writes. They are most of a study's bytes. The analysis needs the token records for the
#: Tier 0 outcomes and for the evals that read them, and for nothing else.
SLIM_SKIPPED_NAMES = frozenset({TOKEN_FRAMES_NAME})
SLIM_SKIPPED_SUFFIXES = frozenset({".eval"})
#: The note a slim bundle carries at its root, so that it is not taken for a complete one.
SLIM_NOTE_NAME = "SLIM.md"
SLIM_NOTE = (
    "# Slim bundle\n\n"
    "This archive is a study without its token records (`tier0.jsonl.zst`, and the\n"
    "`tier0.jsonl` of a run made before December 2026) and without the\n"
    "logs of Inspect (`*.eval`). Everything else is here: the frozen study, the\n"
    "pre-registration, every reply, score, judgement, flag and taint, and the analyses.\n\n"
    "An analysis run on this archive has no value for the outcomes computed from the\n"
    "token records: the evals on the token stream and the evals that guess the source\n"
    "of a reply. Download the complete bundle to reproduce those.\n"
)


# -- helpers -------------------------------------------------------------------


#: The bundle's own name for :func:`qr_llm_evals.hashing.normalize_lf`.
normalise_lf = normalize_lf


def prereg_sha256(markdown: str) -> str:
    """SHA-256 of the prereg Markdown as UTF-8 LF bytes (spec D-11)."""
    return text_sha256(markdown)


def derive_study_id(study: StudyConfig) -> str:
    """Default study id: ``s_<first 12 hex of config_hash>``."""
    return f"s_{config_hash(study)[:12]}"


def _norm_key(key: str) -> str:
    return key.lower().replace("-", "_")


def _is_stripped(key: str) -> bool:
    norm = _norm_key(key)
    return norm in STRIPPED_KEYS or norm.startswith(STRIPPED_PREFIXES)


def strip_provider_metadata(obj: Any) -> Any:
    """Return a deep copy of ``obj`` with provider header / request-id keys removed."""
    if isinstance(obj, dict):
        return {
            k: strip_provider_metadata(v)
            for k, v in obj.items()
            if not (isinstance(k, str) and _is_stripped(k))
        }
    if isinstance(obj, list):
        return [strip_provider_metadata(v) for v in obj]
    return obj


def licence_data_text() -> str:
    return normalise_lf(
        resources.files("qr_llm_evals.store").joinpath("LICENSE-data").read_text(encoding="utf-8")
    )


#: README paragraph of a study with a design block. A study without one has no
#: first-full-run rule and no such file, and its README keeps the text it always had.
_RUN_ORDER_NOTE = """
A full run of a study with a design block also has
`runs/<run_id>/run-order.json`: the full runs of the study that came before
it, written by its first analysis. Keep it with the run. Only a study's first
full run is confirmatory, and this file is what tells a re-analysis of one
run which it was.
"""


#: README paragraph on the result-check records. The README of a study
#: without a design block is pinned and keeps the text it always had, so the
#: paragraph is written for a study with a design block only. The files
#: themselves are in every bundle that has them.
_RESULT_CHECKS_NOTE = """
When a result check flagged a sample, the run also has
`runs/<run_id>/flags.jsonl`: one line for each flag, with the sample, the kind
of flag and what the harness counted. A flag never excludes a sample. What
excludes a sample is a line of `taints.jsonl` that names it, with one
exception: a `stream_error` line does not exclude a sample that has a
completed reply in `generations.jsonl` and no taint of another kind (the
attempt that failed was generated again after a resume). Each time a check
stopped the run, `run.json` lists the stop under `halts`, with what the check
saw and when the host resumed.

A reply with more than 1% of its tokens not drawn from its arm's entropy
source was set aside and the sample was generated again on that arm. Such a
reply is not in `generations.jsonl`: it is a line of
`set_aside/generations.jsonl` beside it (with `set_aside: true`, its `attempt`
and `provenance.fallback_share`), and its token records are in
`set_aside/tier0.jsonl.zst`. No analysis reads these two files except the table
that counts them. A reply in `generations.jsonl` with an `attempt` above 1 was
generated in place of one that was set aside.
"""

#: README paragraph on the file of token records. Written for a study with a
#: design block only, for the reason given above; the layout of such a study
#: names the file as it is written now.
_TOKEN_RECORDS_NOTE = f"""
The token records of an eval are in `{TOKEN_FRAMES_NAME}` beside its
`generations.jsonl`: JSON lines, one for each token of each reply, in zstd
frames, one frame for each reply. `zstd -dc {TOKEN_FRAMES_NAME}` prints the
lines. A run made before December 2026 has them in a plain `tier0.jsonl`, and
a run that was begun before and resumed after has both files.
"""


def _readme(study_id: str, cfg_hash: str, prereg_hash: str, *, designed: bool) -> str:
    # Only a study with a design block has a first-full-run rule and a run-order.json.
    run_order_note = (
        (_RUN_ORDER_NOTE if designed else "") + _RESULT_CHECKS_NOTE + _TOKEN_RECORDS_NOTE
    )
    token_file = TOKEN_FRAMES_NAME
    return f"""# Study bundle `{study_id}`

This directory is the complete, self-describing record of one pre-registered
study run by the qr-llm-evals harness (https://evals.entropic.science).

## Verify

- `study.json` holds the frozen study configuration; `config_hash`
  (`{cfg_hash}`) is the SHA-256 of its canonical JSON
  (sorted keys, no whitespace, UTF-8).
- `prereg.md` is the published pre-registration; `prereg.sha256`
  (`{prereg_hash}`) is `sha256sum` over its UTF-8 LF bytes:
  `sha256sum -c prereg.sha256`.
- Every `runs/<run_id>/run.json` records `config_hash` and `prereg_hash`; a
  run whose hashes differ from the files above was **not** run under this
  pre-registration.

## Layout

```
study.json · prereg.md · prereg.sha256 · expectations.md · LICENSE-data · README.md
runs/<run_id>/run.json · readiness.json · taints.jsonl
runs/<run_id>/arms/<arm_id>/cards/<card_id>/{{generations.jsonl, {token_file}, judge/, scores/, inspect/}}
runs/<run_id>/sessions/<session_id>.json · questionnaires.jsonl · observers.jsonl
runs/<run_id>/analysis/<analysis_id>/{{plan.json, tables/, figures/, narrative.md, manifest.json}}
```

Withdrawn runs stay in the bundle with `withdrawn: true` in `run.json` and a
`WITHDRAWN.md` banner; nothing is deleted from a study.
{run_order_note}
## Re-run the analysis

```
pip install "qr-llm-evals[analysis]"
python -m qr_llm_evals.analysis --bundle <this directory> --run <run_id>
```

Statistics and figures are produced by scripts only; `narrative.md` is the
only LLM-written file and every number in it is checked against `tables/`.

## Licence

Raw study data in this bundle is released under CC BY 4.0 (`LICENSE-data`).
Prose (`prereg.md`, `narrative.md`) is CC BY-SA 4.0.
"""


# -- frozen study --------------------------------------------------------------


def write_frozen_study(
    root: DataRoot,
    study: StudyConfig,
    prereg_md: str,
    *,
    study_id: str | None = None,
    frozen_at: datetime | None = None,
) -> StudyDir:
    """Freeze ``study`` + its prereg under ``studies/<study_id>/``; returns the dir.

    Re-freezing the *same* config is a no-op; a different config under an
    existing ``study_id`` is refused (``FileExistsError``) - the prereg hash
    would otherwise silently stop matching the published document.
    """
    cfg_hash = config_hash(study)
    sid = study_id or derive_study_id(study)
    study_dir = root.study(sid)
    prereg_text = normalise_lf(prereg_md)
    p_hash = prereg_sha256(prereg_text)

    if study_dir.study_json.exists():
        existing = read_json(study_dir.study_json)
        if existing.get("config_hash") != cfg_hash:
            raise FileExistsError(
                f"study {sid!r} is already frozen with config_hash "
                f"{existing.get('config_hash')}; refusing to overwrite with {cfg_hash}"
            )
        if study_dir.prereg_sha256.exists():
            existing_hash = study_dir.prereg_sha256.read_text(encoding="utf-8").split()[0]
            if existing_hash != p_hash:
                raise FileExistsError(
                    f"study {sid!r} already has prereg {existing_hash}; refusing to replace"
                )
        return study_dir

    study_dir.path.mkdir(parents=True, exist_ok=True)
    at = (frozen_at or datetime.now(UTC)).isoformat(timespec="seconds")
    write_json(
        study_dir.study_json,
        {
            "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
            "study_id": sid,
            "config_hash": cfg_hash,
            "prereg_hash": p_hash,
            "frozen_at": at,
            "config": json.loads(canonical_json(study)),
        },
    )
    write_text(study_dir.prereg_md, prereg_text)
    write_text(study_dir.prereg_sha256, f"{p_hash}  prereg.md\n")
    write_text(study_dir.expectations_md, normalise_lf(study.expectations).rstrip("\n") + "\n")
    write_text(study_dir.licence_data, licence_data_text())
    write_text(
        study_dir.readme_md, _readme(sid, cfg_hash, p_hash, designed=study.design is not None)
    )
    return study_dir


#: How a page lists a stored study, or a run of it, whose conditioning block
#: names the retired hashes. The record stays on disk untouched (invariant 4).
RETIRED_CONDITIONING_NOTE = "cannot be read: made with retired hash conditioning"


class UnreadableStudyError(ValueError):
    """A stored study that no longer validates because it names retired hash conditioning."""


def has_retired_conditioning(config: Any) -> bool:
    """Whether a stored study config names the retired ``hash_truncate`` conditioning."""
    block = config.get("conditioning") if isinstance(config, dict) else None
    return isinstance(block, dict) and (
        block.get("mode") == RETIRED_CONDITIONING_MODE
        or any(key in block for key in RETIRED_CONDITIONING_KEYS)
    )


def frozen_study_note(study_dir: StudyDir) -> str | None:
    """:data:`RETIRED_CONDITIONING_NOTE` for a frozen study that names a retired hash, else ``None``."""
    try:
        data = read_json(study_dir.study_json)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and has_retired_conditioning(data.get("config")):
        return RETIRED_CONDITIONING_NOTE
    return None


def load_frozen_study(study_dir: StudyDir) -> StudyConfig:
    """Parse ``study.json`` back into a validated :class:`StudyConfig` (hash re-checked).

    A study made with the retired hash conditioning is refused with
    :class:`UnreadableStudyError`; its files are left as they are.
    """
    data = read_json(study_dir.study_json)
    if has_retired_conditioning(data.get("config")):
        raise UnreadableStudyError(
            f"{study_dir.study_json}: {RETIRED_CONDITIONING_NOTE}. {RETIREMENT_MESSAGE}"
        )
    study = StudyConfig.model_validate(data["config"])
    if config_hash(study) != data["config_hash"]:
        raise ValueError(f"{study_dir.study_json}: config_hash does not match its config")
    return study


# -- bundle export -------------------------------------------------------------


def _export_files(study_dir: StudyDir, *, slim: bool = False) -> Iterator[Path]:
    for path in sorted(p for p in study_dir.path.rglob("*") if p.is_file()):
        if path.suffix in _SKIP_SUFFIXES or path.name.endswith(".tmp"):
            continue
        if slim and (path.name in SLIM_SKIPPED_NAMES or path.suffix in SLIM_SKIPPED_SUFFIXES):
            continue
        yield path


def _stripped_bytes(path: Path) -> bytes | None:
    """Transformed content for JSON files, ``None`` for files copied verbatim."""
    if path.suffix == ".json":
        data = strip_provider_metadata(json.loads(path.read_text(encoding="utf-8")))
        return (
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
    return None


def _key_pattern() -> re.Pattern[bytes]:
    names = sorted(key.replace("_", "[-_]") + '"' for key in STRIPPED_KEYS)
    names += [prefix.replace("_", "[-_]") for prefix in STRIPPED_PREFIXES]
    # An escaped printable ASCII character (a ``\u00..`` escape for a letter) could
    # spell a stripped key without matching its name; no encoder the harness uses
    # writes one, and a line that has one takes the slow path.
    alternatives = "|".join(names).encode("ascii")
    return re.compile(rb'"(?:' + alternatives + rb")|\\u00[2-7]", re.IGNORECASE)


#: Matches every JSONL line that *may* hold a stripped key (false positives are
#: fine: such a line is parsed and stripped; every other line is copied as is).
_MAY_HOLD_STRIPPED_KEY = _key_pattern()


def _jsonl_lines(path: Path, end: int) -> Iterator[bytes]:
    """The exported lines of the first ``end`` bytes of a JSONL file.

    Same rows as ``artifacts.iter_jsonl`` (blank and truncated lines and non-objects
    are left out), one at a time, so a file of any size costs one line of
    memory. A line that cannot hold a stripped key is not re-encoded.
    """
    with open(path, "rb") as fh:
        while (raw := fh.readline(end - fh.tell())) != b"":
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if _MAY_HOLD_STRIPPED_KEY.search(line):
                text = json.dumps(strip_provider_metadata(row), ensure_ascii=False, allow_nan=False)
                line = text.encode("utf-8")
            yield line + b"\n"


class _ZstdSink(io.RawIOBase):
    """File-like sink for ``tarfile`` that compresses into a drainable buffer."""

    def __init__(self, level: int) -> None:
        super().__init__()
        self._cobj = zstandard.ZstdCompressor(level=level).compressobj()
        self._buf = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        chunk = bytes(data)
        self._buf += self._cobj.compress(chunk)
        return len(chunk)

    def drain(self) -> bytes:
        out = bytes(self._buf)
        self._buf.clear()
        return out

    def finish(self) -> bytes:
        self._buf += self._cobj.flush()
        return self.drain()


def iter_bundle(
    root: DataRoot,
    study_id: str,
    *,
    level: int = ZSTD_LEVEL,
    chunk_files: int = 1,
    slim: bool = False,
) -> Iterator[bytes]:
    """Stream ``studies/<study_id>/`` as a ``tar.zst`` (R-6 stripping applied).

    Yields compressed chunks as files are added, so a multi-GB study never
    sits in memory. Member names are ``<study_id>/<relative path>``.
    ``slim`` leaves out the token records and the Inspect logs and adds
    ``SLIM.md``, which says so.
    """
    study_dir = root.study(study_id)
    if not study_dir.study_json.is_file():
        raise FileNotFoundError(f"study {study_id!r} is not frozen under {root.studies_dir}")
    sink = _ZstdSink(level)
    with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        if slim:
            note = SLIM_NOTE.encode("utf-8")
            note_info = tarfile.TarInfo(name=f"{study_id}/{SLIM_NOTE_NAME}")
            note_info.size = len(note)
            note_info.mtime = int(study_dir.study_json.stat().st_mtime)
            note_info.mode = 0o644
            tar.addfile(note_info, io.BytesIO(note))
        for n, path in enumerate(_export_files(study_dir, slim=slim), start=1):
            rel = path.relative_to(study_dir.path).as_posix()
            info = tarfile.TarInfo(name=f"{study_id}/{rel}")
            info.mtime = int(path.stat().st_mtime)
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            content = _stripped_bytes(path)
            if content is not None:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
            elif path.suffix == ".jsonl":
                # A tar member states its size before its bytes, so the lines are
                # produced twice: once to count, once to write. Both passes stop at
                # the size the file has now; a run still appending to it cannot
                # make them disagree. The member is written here, block by block,
                # and not through ``addfile``, so a large file is sent while it is
                # read and the download does not stall on it.
                end = path.stat().st_size
                info.size = sum(len(line) for line in _jsonl_lines(path, end))
                tar.addfile(info)  # the header alone
                out = tar.fileobj
                if out is None:  # only after close(); keeps the type checker honest
                    raise ValueError("bundle archive is closed")
                block = bytearray()
                for line in _jsonl_lines(path, end):
                    block += line
                    if len(block) >= _WRITE_BLOCK:
                        out.write(bytes(block))
                        block.clear()
                        chunk = sink.drain()
                        if chunk:
                            yield chunk
                padding = -info.size % tarfile.BLOCKSIZE
                out.write(bytes(block) + tarfile.NUL * padding)
                tar.offset += info.size + padding
            else:
                info.size = path.stat().st_size
                with open(path, "rb") as fh:
                    tar.addfile(info, fh)
            if n % chunk_files == 0:
                chunk = sink.drain()
                if chunk:
                    yield chunk
    tail = sink.finish()
    if tail:
        yield tail


def write_bundle(root: DataRoot, study_id: str, dest: Path, *, level: int = ZSTD_LEVEL) -> Path:
    """Materialise :func:`iter_bundle` to ``dest`` (``<study_id>.tar.zst``)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as fh:
        for chunk in iter_bundle(root, study_id, level=level):
            fh.write(chunk)
    return dest


# -- the state of a bundle --------------------------------------------------------


def _export_rules() -> str:
    """What the export does to a file, as text: a change to it makes every built bundle stale."""
    return json.dumps(
        [
            BUNDLE_SCHEMA_VERSION,
            sorted(STRIPPED_KEYS),
            sorted(STRIPPED_PREFIXES),
            sorted(_SKIP_SUFFIXES),
            sorted(SLIM_SKIPPED_NAMES),
            sorted(SLIM_SKIPPED_SUFFIXES),
            SLIM_NOTE,
        ]
    )


def bundle_state(study_dir: StudyDir, *, slim: bool = False) -> str:
    """A name for what a bundle of the study would hold now.

    The path, size and modification time of every file the bundle exports, and
    the export rules. It reads no file, so it costs one directory walk. Two
    calls give the same name exactly when no exported file was written,
    added or removed in between.
    """
    digest = hashlib.sha256(_export_rules().encode("utf-8"))
    for path in _export_files(study_dir, slim=slim):
        stat = path.stat()
        rel = path.relative_to(study_dir.path).as_posix()
        digest.update(f"{rel}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:32]


def extract_bundle(source: Path, dest: Path) -> Path:
    """Unpack a downloaded ``<study_id>.tar.zst`` under ``dest``; returns the study directory.

    Streams member by member, so a multi-GB bundle never sits in memory. Only
    ordinary files and directories inside ``dest`` are accepted, and a file that
    already exists is never overwritten (``FileExistsError``): unpack into a new
    folder.
    """
    root = dest.resolve()
    tops: set[str] = set()
    with (
        open(source, "rb") as fh,
        zstandard.ZstdDecompressor().stream_reader(fh) as reader,
        tarfile.open(fileobj=reader, mode="r|") as tar,
    ):
        for member in tar:
            target = (root / member.name).resolve()
            if target == root or not target.is_relative_to(root):
                raise ValueError(f"{source}: unsafe member path {member.name!r}")
            tops.add(target.relative_to(root).parts[0])
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            stream = tar.extractfile(member) if member.isfile() else None
            if stream is None:
                raise ValueError(f"{source}: {member.name!r} is not an ordinary file")
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as out:
                shutil.copyfileobj(stream, out, 1 << 20)
    if len(tops) != 1 or not (root / next(iter(tops)) / "study.json").is_file():
        raise ValueError(f"{source} is not a study bundle (no single <study_id>/study.json)")
    return root / next(iter(tops))


def read_bundle(source: Path | bytes | Iterable[bytes]) -> dict[str, bytes]:
    """Decompress + untar a bundle into ``{member name: bytes}`` (tests, re-analysis)."""
    if isinstance(source, Path):
        raw = source.read_bytes()
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = b"".join(source)
    data = zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    out: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            fh = tar.extractfile(member)
            if fh is not None:
                out[member.name] = fh.read()
    return out


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "RETIRED_CONDITIONING_NOTE",
    "STRIPPED_KEYS",
    "STRIPPED_PREFIXES",
    "ZSTD_LEVEL",
    "UnreadableStudyError",
    "bundle_state",
    "derive_study_id",
    "extract_bundle",
    "frozen_study_note",
    "has_retired_conditioning",
    "iter_bundle",
    "licence_data_text",
    "load_frozen_study",
    "normalise_lf",
    "prereg_sha256",
    "read_bundle",
    "strip_provider_metadata",
    "write_bundle",
    "write_frozen_study",
]
