"""The nightly backup (``infra/qr-llm-evals-backup.py``): what it copies and what it never does.

The script is installed on the box as a root command outside every release, so
it is loaded here from its file. Each test works in ``tmp_path``.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import sqlite3
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "infra" / "qr-llm-evals-backup.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("qr_llm_evals_backup", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def test_no_backup_holds_the_key_of_the_saved_judge_keys() -> None:
    """The server key and the ciphertext in accounts.sqlite are never in one backup."""
    template = (ROOT / "infra" / "qr-llm-evals.env.example").read_text(encoding="utf-8")
    line = next(x for x in template.splitlines() if x.startswith("QR_EVALS_KEY_ENCRYPTION_FILE="))
    key_dir = Path(line.split("=", 1)[1]).parent
    assert key_dir.parent.as_posix() == "/etc"
    assert key_dir.name not in _load().ETC_DIRS


@pytest.fixture
def backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script with every path of the box moved under ``tmp_path``."""
    module = _load()
    monkeypatch.setattr(module, "DEST", tmp_path / "backups")
    monkeypatch.setattr(module, "ACCOUNTS", tmp_path / "data" / "accounts.sqlite")
    monkeypatch.setattr(module, "ETC_ROOT", tmp_path / "etc")
    monkeypatch.setattr(
        module,
        "DATABASES",
        {
            "accounts-pilot": tmp_path / "pilot" / "data" / "accounts.sqlite",
            "qbert0g": tmp_path / "qbert0g" / "qbert0g.db",
        },
    )
    monkeypatch.setattr(module, "QBERT0G_DATA", tmp_path / "qbert0g")
    monkeypatch.setattr(
        module,
        "DATA_ROOTS",
        {"runs": tmp_path / "data", "runs-pilot": tmp_path / "pilot" / "data"},
    )
    monkeypatch.setattr(module, "OPERATOR_ASSETS", tmp_path / "assets" / "operator")
    monkeypatch.setattr(module, "MIN_FREE_BYTES", 0)
    try:
        os.symlink("target", tmp_path / "probe")
    except OSError:  # Windows without the right to make links: the "latest" names become files

        def point(link: Path, name: str) -> None:
            link.write_text(name, encoding="utf-8")

        monkeypatch.setattr(module, "_point", point)
    return module


def _write(path: Path, text: str, *, later: int = 0) -> Path:
    """Write a file. ``later`` moves its time on by that many seconds: two writes within
    one tick of the file system's clock would otherwise look like no change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    if later:
        at = path.stat().st_mtime_ns + later * 10**9
        os.utime(path, ns=(at, at))
    return path


def _files(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes().decode("utf-8", errors="replace")
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _copy(backup: ModuleType, live: Path, copy: Path, kept: Path, floor: int = 0) -> Any:
    return backup.copy_tree(live, copy, kept, volume=copy.parent, floor=floor)


@pytest.mark.parametrize("name", ["tier0.jsonl", "tier0.jsonl.zst"])
def test_a_growing_file_of_json_lines_costs_its_own_size_once(
    backup: ModuleType, tmp_path: Path, name: str
) -> None:
    """A token file grows every night of a run of weeks. Before, the copy's previous
    version was kept each night, so the copy grew by the file's whole size every night.

    The same holds for the token records in zstd frames (``tier0.jsonl.zst``): a
    frame is appended for each reply, and the file is nearly all the bytes of a run.
    """
    live, copy, kept = tmp_path / "live", tmp_path / "copy", tmp_path / "kept"
    copy.parent.mkdir(exist_ok=True)
    tokens = _write(live / "run1" / name, '{"n": 1}\n{"n": 2}\n')
    first = _copy(backup, live, copy, kept)
    assert (first.new, first.written) == (1, tokens.stat().st_size)

    _write(tokens, '{"n": 1}\n{"n": 2}\n{"n": 3}\n', later=1)
    second = _copy(backup, live, copy, kept)
    assert (second.grown, second.replaced, second.written) == (1, 0, len('{"n": 3}\n'))
    assert _files(copy) == _files(live)
    assert not kept.exists()  # nothing was set aside: the old copy is the start of the new
    # A night without a change reads nothing and writes nothing.
    third = _copy(backup, live, copy, kept)
    assert (third.seen, third.new, third.grown, third.replaced, third.written) == (1, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("name", "after"),
    [
        ("tier0.jsonl", '{"n": 9}\n{"n": 2}\n{"n": 3}\n'),  # rewritten, and longer
        ("tier0.jsonl", '{"n": 1}\n'),  # cut short
        ("tier0.jsonl.zst", "other bytes, and more of them"),  # frames, rewritten
        ("run.json", '{"state": "paused"}'),  # a file that is rewritten as a whole
    ],
)
def test_a_file_that_changed_otherwise_keeps_its_older_copy(
    backup: ModuleType, tmp_path: Path, name: str, after: str
) -> None:
    """A file damaged or cut short in the live data must not silently replace a good copy."""
    live, copy, kept = tmp_path / "live", tmp_path / "copy", tmp_path / "kept"
    copy.parent.mkdir(exist_ok=True)
    before = '{"n": 1}\n{"n": 2}\n'
    _write(live / "run1" / name, before)
    _copy(backup, live, copy, kept)
    _write(live / "run1" / name, after, later=1)
    tally = _copy(backup, live, copy, kept)
    assert (tally.replaced, tally.grown) == (1, 0)
    assert _files(copy) == {f"run1/{name}": after}
    assert _files(kept) == {f"run1/{name}": before}


def test_nothing_is_deleted_from_the_copy(backup: ModuleType, tmp_path: Path) -> None:
    live, copy, kept = tmp_path / "live", tmp_path / "copy", tmp_path / "kept"
    copy.parent.mkdir(exist_ok=True)
    gone = _write(live / "run1" / "generations.jsonl", "{}\n")
    _copy(backup, live, copy, kept)
    gone.unlink()
    _copy(backup, live, copy, kept)
    assert _files(copy) == {"run1/generations.jsonl": "{}\n"}
    # The one removal in the script is the pruning of old accounts and etc files.
    source = SCRIPT.read_text(encoding="utf-8")
    assert source.count(".unlink(") == 2 and "rmtree" not in source and "os.remove" not in source
    assert "old.unlink()" in source and "fresh.unlink(missing_ok=True)" in source


def test_a_temporary_file_is_left_out_and_a_vanished_one_does_not_end_the_copy(
    backup: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that is writing renames ``run.json.tmp`` into place. rsync ended with 24 on a
    file that vanished, and the script stopped there without copying the rest."""
    live, copy, kept = tmp_path / "live", tmp_path / "copy", tmp_path / "kept"
    copy.parent.mkdir(exist_ok=True)
    _write(live / "a" / "run.json.tmp", "half")
    doomed = _write(live / "a" / "run.json", "{}")
    _write(live / "b" / "scores.jsonl", "{}\n")
    write = backup._write_range

    def vanishing(source: Path, out: Path, start: int, end: int, mode: str) -> int:
        if source == doomed:
            doomed.unlink()
        return int(write(source, out, start, end, mode))

    monkeypatch.setattr(backup, "_write_range", vanishing)
    tally = _copy(backup, live, copy, kept)
    assert (tally.vanished, tally.errors) == (1, [])
    assert {name for name in _files(copy) if not name.endswith(".part")} == {"b/scores.jsonl"}


def test_a_file_that_fails_is_reported_and_the_others_are_still_copied(
    backup: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a.jsonl", "b.jsonl", "c.jsonl"):
        _write(tmp_path / "data" / "studies" / "s1" / name, name)
    write = backup._write_range

    def failing(source: Path, out: Path, start: int, end: int, mode: str) -> int:
        if source.name == "b.jsonl":
            raise PermissionError(13, "Permission denied", str(source))
        return int(write(source, out, start, end, mode))

    monkeypatch.setattr(backup, "_write_range", failing)
    backup.DEST.mkdir()
    with pytest.raises(RuntimeError, match=r"1 files could not be copied \(s1.b\.jsonl"):
        backup.backup_tree(
            tmp_path / "data" / "studies", backup.DEST / "runs" / "studies", tmp_path
        )
    assert sorted(_files(backup.DEST / "runs" / "studies")) == ["s1/a.jsonl", "s1/c.jsonl"]


def test_the_copy_never_fills_the_disk_it_shares_with_the_runs(
    backup: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live, copy, kept = tmp_path / "live", tmp_path / "copy", tmp_path / "kept"
    copy.parent.mkdir(exist_ok=True)
    _write(live / "tier0.jsonl", "x" * 100)
    monkeypatch.setattr(backup, "free_bytes", lambda path: 1000)
    with pytest.raises(backup.NoSpace, match="always leaves 950 free"):
        _copy(backup, live, copy, kept, floor=950)  # 1000 free, 100 needed, 950 must stay
    assert not copy.exists()
    assert _copy(backup, live, copy, kept, floor=900).new == 1


def test_a_link_in_the_live_data_is_not_followed(backup: ModuleType, tmp_path: Path) -> None:
    """The live trees belong to the service user and the backup runs as root."""
    live, copy, kept = tmp_path / "live", tmp_path / "copy", tmp_path / "kept"
    copy.parent.mkdir(exist_ok=True)
    secret = _write(tmp_path / "secret", "root only")
    _write(live / "real.jsonl", "{}\n")
    try:
        os.symlink(secret, live / "link.jsonl")
    except OSError:
        pytest.skip("this machine cannot make a symbolic link")
    _copy(backup, live, copy, kept)
    assert _files(copy) == {"real.jsonl": "{}\n"}


def _accounts(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    with db:
        db.execute("CREATE TABLE accounts (name TEXT)")
        db.execute("INSERT INTO accounts VALUES ('jachym')")
    db.close()


def _box(backup: ModuleType, tmp_path: Path) -> None:
    _accounts(backup.ACCOUNTS)
    _accounts(backup.DATABASES["qbert0g"])
    _write(backup.QBERT0G_DATA / "provenance.jsonl", '{"device": "card-0"}\n')
    _write(backup.QBERT0G_DATA / "provenance.jsonl.1", '{"device": "card-1"}\n')
    for name in backup.ETC_DIRS:
        _write(tmp_path / "etc" / name / "settings.env", f"{name}\n")
    _write(tmp_path / "data" / "studies" / "s1" / "runs" / "r1" / "run.json", "{}")
    _write(tmp_path / "data" / "_quarantine" / "q1" / "note.md", "why")
    _write(tmp_path / "data" / "index.sqlite", "derived")
    _write(tmp_path / "pilot" / "data" / "studies" / "canary" / "tier0.jsonl", "{}\n")
    _write(tmp_path / "assets" / "operator" / "gated.csv", "a,b\n")
    _write(tmp_path / "assets" / "hf" / "model.bin", "fetched again")


def test_one_night_copies_every_part_and_the_pilot_too(
    backup: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The canary of 12 December 2026 lived under the pilot instance's data root, which
    the backup did not copy at all."""
    _box(backup, tmp_path)
    assert backup.main() == 0
    out = capsys.readouterr().out
    assert "backup ok: " in out and "runs-pilot/studies: 1 files; 1 new" in out
    dest = backup.DEST
    copied = _files(dest)
    assert copied["runs/studies/s1/runs/r1/run.json"] == "{}"
    assert copied["runs/_quarantine/q1/note.md"] == "why"
    assert copied["runs-pilot/studies/canary/tier0.jsonl"] == "{}\n"
    assert copied["assets-operator/gated.csv"] == "a,b\n"
    # The index is rebuilt from the run folders, and the rest of the asset store is fetched again.
    assert not [name for name in copied if "index.sqlite" in name or "model.bin" in name]
    (db_copy,) = dest.glob("accounts-2*.sqlite")
    db = sqlite3.connect(db_copy)
    assert db.execute("SELECT name FROM accounts").fetchall() == [("jachym",)]
    db.close()
    # The entropy server's key database, its provenance log (not the raw database), and
    # the engine's and the entropy server's settings: a lost system disk loses none of them.
    (qbert0g_copy,) = dest.glob("qbert0g-2*.sqlite")
    assert qbert0g_copy.stat().st_size > 0
    assert copied["provenance/provenance.jsonl"] == '{"device": "card-0"}\n'
    assert copied["provenance/provenance.jsonl.1"] == '{"device": "card-1"}\n'
    assert not [name for name in copied if name.startswith("provenance/qbert0g")]
    assert "accounts-pilot: " in out and "is not there; nothing to copy" in out
    (archive,) = dest.glob("etc-2*.tgz")
    with tarfile.open(archive) as tar:
        assert {f"{name}/settings.env" for name in backup.ETC_DIRS} <= set(tar.getnames())
    assert {"qr-server", "qbert0g"} <= set(backup.ETC_DIRS)
    assert (dest / "accounts-latest.sqlite").exists() and (dest / "etc-latest.tgz").exists()


def test_a_part_that_fails_does_not_keep_the_others_from_running(
    backup: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _box(backup, tmp_path)
    backup.ACCOUNTS.write_bytes(b"this is not a database")
    assert backup.main() == 1
    captured = capsys.readouterr()
    assert "accounts: FAILED: DatabaseError" in captured.err
    assert "backup FAILED (accounts): " in captured.err and "backup ok" not in captured.out
    copied = _files(backup.DEST)
    assert "runs/studies/s1/runs/r1/run.json" in copied
    assert "runs-pilot/studies/canary/tier0.jsonl" in copied
    assert list(backup.DEST.glob("etc-2*.tgz"))


def test_a_box_without_a_pilot_instance_is_in_order(backup: ModuleType, tmp_path: Path) -> None:
    _box(backup, tmp_path)
    backup.DATA_ROOTS["runs-pilot"] = tmp_path / "no-such-instance" / "data"
    assert backup.main() == 0
    assert not (backup.DEST / "runs-pilot").exists()


def test_only_old_accounts_and_etc_files_are_pruned(backup: ModuleType, tmp_path: Path) -> None:
    dest = tmp_path / "backups"
    for day in range(1, 6):
        _write(dest / f"accounts-2026120{day}T033000Z.sqlite", "db")
        _write(dest / f"etc-2026120{day}T033000Z.tgz", "tar")
    _write(dest / "runs" / "studies" / "s1" / "accounts-20200101T000000Z.sqlite", "a study's file")
    _write(dest / "runs" / "changed-20261201T033000Z" / "studies" / "run.json", "older version")
    assert backup.prune(dest, 2).startswith("6 old files removed")
    left = sorted(p.name for p in dest.iterdir() if p.is_file())
    assert left == [
        "accounts-20261204T033000Z.sqlite",
        "accounts-20261205T033000Z.sqlite",
        "etc-20261204T033000Z.tgz",
        "etc-20261205T033000Z.tgz",
    ]
    assert len(_files(dest / "runs")) == 2


def test_the_script_needs_nothing_but_the_standard_library() -> None:
    """It runs as root under the system's Python, outside every release."""
    raw = SCRIPT.read_bytes()
    assert raw.startswith(b"#!/usr/bin/python3\n") and b"\r" not in raw
    imported: set[str] = set()
    for node in ast.walk(ast.parse(raw)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)
    assert "subprocess" not in imported
    backup = _load()
    assert backup.DEST.as_posix() == "/var/backups/qr-llm-evals"
    assert set(backup.DATA_ROOTS) == {"runs", "runs-pilot"}
    assert backup.RUN_PARTS == ("studies", "_quarantine")
    assert backup.OPERATOR_ASSETS.as_posix() == "/var/lib/qr-llm-evals-assets/operator"
    assert backup.MIN_FREE_BYTES == 50 * 2**30
