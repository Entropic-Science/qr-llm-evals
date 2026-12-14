"""Build :class:`Tier0Record` lists from the engine token log and/or API logprobs (spec §2.6, D-8).

Two acquisition paths, one builder:

* ``engine_log`` — DEP-1 (qr-sampler per-request export): the file
  ``QR_TOKEN_LOG_DIR/<request_id>.jsonl`` where ``request_id`` is the
  ``sample_ref`` the harness set on the request, as qr-sampler's
  ``logging/token_log.py`` writes it. Its first line is the header (the
  layout's version, the sampler's version, the source the request was routed
  to); then one line per token (``token_index, token_id, timestamp_ns,
  u_value, cdf_lo, cdf_hi, token_rank, token_prob, temperature_used,
  min_p_used, num_candidates, choice_entropy, entropy_is_fallback,
  sample_count, …``). The exact ``u`` and CDF bracket of every token are there
  whatever its rank, so no top-k depth limits the engine path. What a reader
  has to know:

  * **The layout has a version and the reader requires one it knows**
    (:data:`SUPPORTED_LOG_VERSIONS`). A log without a header is layout 1: its
    ``timestamp_ns`` is a counter of the engine's machine, not a time of day,
    and it lacks keys this reader would store as empty. Such a log is refused,
    which taints the one sample; readiness refuses the engine before that.
  * **The source is a fact of the request**, in the header, not of a token.
    ``is_fallback`` is on every record and says whether that token got it. A
    record has no field for the source; the reader compares the header with
    what the request asked for (:class:`LogExpectation`).
  * ``top_entries`` is on the first token's row only.
  * ``shannon_entropy``, the entropy of the model's distribution before the
    sampler acts, is not in the log at all. The entropy the log has is
    ``choice_entropy``, of the distribution the draw selected from, and
    ``mean_entropy`` is computed from that (``records.selection_entropy``).
  * The engine samples a step or two past the token that ends a reply, so a
    log can hold more token rows than the reply has tokens (26 rows for a
    reply of 24 on the box). The first rows, up to the reply's length, are
    the reply's.
* ``api_logprobs`` — degraded: only vLLM ``logprobs`` / ``top_logprobs`` from
  the chat-completions stream (:class:`~qr_llm_evals.client.sse.TokenLogprob`
  or its ``as_record()`` dict). Gives ``token_id`` (real only under
  ``--return-tokens-as-token-ids``, otherwise a stable text hash), the raw
  ``logprob``, ``rank_raw`` within the returned top-k (k = the configured
  ``top_logprobs`` depth, ``QR_EVALS_TOP_LOGPROBS``; 20 by default, not a hard
  limit) and the truncated ``entropy_raw_top20``. ``u`` / ``cdf_*`` / ``p_post`` / ``choice_entropy`` are
  **absent** — never approximated — so T0-a and T4-l report *unavailable*.

``entropy_raw_top20`` is derived on both paths from the API's top-k and is a
**truncated** entropy (the mass outside the returned top-k is ignored); tables
must label it as such (:data:`ENTROPY_RAW_TOP20_LABEL`). The field keeps its
historical name for contract stability; it holds the configured top-k.

Whatever is wrong with a source, :func:`build_records` raises
:class:`AcquisitionError` and nothing else, and it never returns a record that
cannot be written (a non-finite number). The runner turns that error into a
taint on the one sample; an unexpected exception type here used to end the run.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from qr_llm_evals.tier0.records import entropy_nats, token_id_from_api_token
from qr_llm_evals.tier0.schema import Tier0Record, TopEntry, Window

#: How every table must label the API-derived entropy column.
ENTROPY_RAW_TOP20_LABEL = (
    "entropy of the raw returned top-k mass (truncated; mass outside the returned top-k ignored)"
)

#: Engine-log fields the builder needs beyond the API (DEP-1). Missing ⇒ the
#: line is not a DEP-1 record and :func:`parse_engine_log` refuses it.
ENGINE_LOG_REQUIRED: tuple[str, ...] = ("token_index", "token_id", "timestamp_ns")
#: The key of an event row of a token log, and the event of a freeze (spec 7.5).
FREEZE_EVENT_KEY = "event"
FREEZE_EVENT = "freeze"
#: The event of the header row, the first line of a log.
HEADER_EVENT = "header"
#: The event of a reply the engine preempted and added again (qr-sampler ``RESUME_EVENT``).
RESUME_EVENT = "resume"
#: SOURCE: qr-sampler ``logging/token_log.py`` ``TOKEN_LOG_VERSION``: the
#: layouts of a token log this reader reads. Version 1 (no header, a monotonic
#: ``timestamp_ns``, the source on the first token's row) is not among them.
SUPPORTED_LOG_VERSIONS: frozenset[int] = frozenset({2})
#: Sanity cap for one request's token log (a Study 1 sample is ≤ 4k tokens).
MAX_ENGINE_LOG_TOKENS = 1_000_000


class AcquisitionError(ValueError):
    """The two sources disagree or a source is malformed for this ``sample_ref``."""


class MissingLogprobError(AcquisitionError):
    """The API returned a token without a log-probability.

    Kept apart from the other acquisition errors because nothing is wrong with
    the sample's randomness: the runner writes no token records and raises a
    flag, where every other acquisition error is a taint.
    """


@dataclass(frozen=True, slots=True)
class ApiToken:
    """Normalised view of one API logprob entry."""

    token: str
    logprob: float
    top_logprobs: tuple[tuple[str, float], ...] = ()


def engine_log_path(log_dir: Path, request_id: str) -> Path:
    """``QR_TOKEN_LOG_DIR/<request_id>.jsonl`` with ``/`` in the id made filesystem-safe."""
    safe = request_id.replace("/", "__")
    return log_dir / f"{safe}.jsonl"


def normalise_api_tokens(chunks: Iterable[Any]) -> list[ApiToken]:
    """Accept ``TokenLogprob`` objects or ``as_record()`` dicts (``top_logprobs`` as pairs or dicts)."""
    out: list[ApiToken] = []
    for index, item in enumerate(chunks):
        if isinstance(item, Mapping):
            token = str(item["token"])
            raw_logprob = item.get("logprob")
            raw_tops = item.get("top_logprobs") or []
        else:
            token = str(item.token)
            raw_logprob = item.logprob
            raw_tops = list(getattr(item, "top_logprobs", ()) or ())
        if raw_logprob is None:
            raise MissingLogprobError(f"token {index} came back without a log-probability")
        logprob = float(raw_logprob)
        tops: list[tuple[str, float]] = []
        for alt in raw_tops:
            if isinstance(alt, Mapping):
                tops.append((str(alt["token"]), float(alt["logprob"])))
            elif isinstance(alt, Sequence) and not isinstance(alt, str | bytes) and len(alt) == 2:
                tops.append((str(alt[0]), float(alt[1])))
            else:
                tops.append((str(alt.token), float(alt.logprob)))
        if logprob > 0:
            raise AcquisitionError(f"API logprob for token {token!r} is positive ({logprob})")
        out.append(ApiToken(token=token, logprob=logprob, top_logprobs=tuple(tops)))
    return out


@dataclass(frozen=True, slots=True)
class LogHeader:
    """The header row of a token log.

    Attributes:
        log_version: The layout of the file, or ``None`` when the row names none.
        sampler_version: The qr-sampler that wrote it.
        entropy_source: The source the engine routed the request to (its
            resolved ``qr_entropy_source_type``), e.g. ``quantum_grpc``.
    """

    log_version: int | None = None
    sampler_version: str | None = None
    entropy_source: str | None = None
    #: The ``qr_request_id`` the log was written for, where the engine names it.
    request_id: str | None = None


@dataclass(frozen=True, slots=True)
class EngineLog:
    """One token log: its header, when it has one, and its token rows by position."""

    header: LogHeader | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LogExpectation:
    """What a request asked of the engine, as far as its token log can confirm it.

    A field left ``None`` is not checked. A log that says otherwise is an
    :class:`AcquisitionError`, so the sample is tainted and not analysed.

    Attributes:
        entropy_source: The ``qr_entropy_source_type`` the request sent. The
            header names where the engine routed the request.
        sample_count: The ``qr_sample_count`` the request sent: the bytes
            behind every token. A row names how many the amplifier read.
    """

    entropy_source: str | None = None
    sample_count: int | None = None
    #: The ``qr_request_id`` the request sent. A header that names another is the
    #: log of another request.
    request_id: str | None = None

    @classmethod
    def of_request(cls, xargs: Mapping[str, Any] | None) -> LogExpectation:
        """The expectation of a request with these ``vllm_xargs``."""
        xargs = xargs or {}
        source = xargs.get("qr_entropy_source_type")
        count = xargs.get("qr_sample_count")
        request = xargs.get("qr_request_id")
        return cls(
            entropy_source=None if source is None else str(source),
            sample_count=count if isinstance(count, int) and not isinstance(count, bool) else None,
            request_id=request if isinstance(request, str) and request else None,
        )


def _header(obj: Mapping[str, Any]) -> LogHeader:
    version = obj.get("log_version")
    sampler = obj.get("sampler_version")
    source = obj.get("entropy_source")
    request = obj.get("request_id")
    return LogHeader(
        log_version=version if isinstance(version, int) and not isinstance(version, bool) else None,
        sampler_version=sampler if isinstance(sampler, str) else None,
        entropy_source=source if isinstance(source, str) else None,
        request_id=request if isinstance(request, str) else None,
    )


def parse_engine_log(path: Path) -> list[dict[str, Any]]:
    """The token rows of one DEP-1 log (:func:`read_engine_log` without the header)."""
    return read_engine_log(path).rows


def read_engine_log(path: Path) -> EngineLog:
    """Read one DEP-1 token log: its header and its token rows.

    The rows are sorted by ``token_index`` and checked for gaps and duplicates.
    The layout's version is not judged here (:func:`check_log_version`), so a
    caller can still say what an unreadable log is.
    """
    header: LogHeader | None = None
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as err:
                if not line.endswith("\n"):
                    # The engine may still be writing a row for a token it
                    # sampled after the reply ended. A last line without its
                    # newline is that row, half written; the rows before it
                    # are complete.
                    break
                raise AcquisitionError(f"{path}:{lineno}: invalid JSON: {err}") from err
            if not isinstance(obj, dict):
                raise AcquisitionError(f"{path}:{lineno}: each line must be an object")
            if FREEZE_EVENT_KEY in obj:
                # An event row (the header, a freeze) is not a token: it holds
                # no position. An event this reader does not know is skipped.
                if obj[FREEZE_EVENT_KEY] == HEADER_EVENT and header is None:
                    header = _header(obj)
                continue
            missing = [k for k in ENGINE_LOG_REQUIRED if k not in obj]
            if missing:
                raise AcquisitionError(f"{path}:{lineno}: not a DEP-1 record, missing {missing}")
            rows.append(obj)
            if len(rows) > MAX_ENGINE_LOG_TOKENS:
                raise AcquisitionError(f"{path}: more than {MAX_ENGINE_LOG_TOKENS} tokens")
    rows.sort(key=lambda r: int(r["token_index"]))
    for expected, row in enumerate(rows):
        if int(row["token_index"]) != expected:
            raise AcquisitionError(
                f"{path}: token_index gap or duplicate at {row['token_index']} (expected {expected})"
            )
    return EngineLog(header=header, rows=rows)


def log_version_problem(header: LogHeader | None) -> str | None:
    """Why a log with this header cannot be read, or ``None`` when it can."""
    supported = ", ".join(str(v) for v in sorted(SUPPORTED_LOG_VERSIONS))
    if header is None:
        return (
            "the token log has no header row: it was written by a qr-sampler older than "
            f"the layout this harness reads ({supported})"
        )
    if header.log_version not in SUPPORTED_LOG_VERSIONS:
        return (
            f"the token log has layout version {header.log_version}; this harness reads {supported}"
        )
    return None


def _check_expectation(
    sample_ref: str, log: EngineLog, rows: Sequence[Mapping[str, Any]], expect: LogExpectation
) -> None:
    """Raise when the log contradicts what the request asked for."""
    written_for = log.header.request_id if log.header is not None else None
    if (
        expect.request_id is not None
        and written_for is not None
        and written_for != expect.request_id
    ):
        raise AcquisitionError(
            f"{sample_ref}: the token log was written for request {written_for!r}, not for "
            f"{expect.request_id!r}"
        )
    routed = log.header.entropy_source if log.header is not None else None
    if expect.entropy_source is not None and routed != expect.entropy_source:
        raise AcquisitionError(
            f"{sample_ref}: the engine routed the request to {routed!r} where it asked for "
            f"{expect.entropy_source!r}"
        )
    if expect.sample_count is None:
        return
    for index, row in enumerate(rows):
        drawn = row.get("sample_count")
        if drawn is not None and drawn != expect.sample_count:
            raise AcquisitionError(
                f"{sample_ref}[{index}]: the token was drawn from {drawn} bytes where the "
                f"request asked for {expect.sample_count}"
            )


@dataclass(frozen=True, slots=True)
class FreezeSummary:
    """The freezes a token log records: how many, and their summed length in milliseconds."""

    count: int
    total_ms: int


def read_freezes(path: Path) -> FreezeSummary | None:
    """The freeze rows of one token log (spec 7.5); ``None`` when it has none.

    qr-sampler writes ``{"event": "freeze", "token_index": k, "frozen_ms": n}``
    before token ``k`` when it lets a frozen research reply go on. A row that
    cannot be read (a half-written last line, a missing or negative
    ``frozen_ms``) still counts as a freeze, with no time: a freeze is a fact
    about the run, never a reason to doubt the sample, so nothing here raises.
    """
    count = 0
    total_ms = 0
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if '"event"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict) or obj.get(FREEZE_EVENT_KEY) != FREEZE_EVENT:
                    continue
                count += 1
                ms = obj.get("frozen_ms")
                if isinstance(ms, int | float) and not isinstance(ms, bool) and math.isfinite(ms):
                    total_ms += max(0, int(ms))
    except OSError:
        return None
    return FreezeSummary(count=count, total_ms=total_ms) if count else None


def read_resumes(path: Path) -> int:
    """How many resume rows one token log has: the engine preempted the reply and added it again.

    qr-sampler writes ``{"event": "resume", "token_index": k}`` when vLLM took
    the reply out of its batch after token ``k - 1`` (its KV cache ran out)
    and added it again. The tokens are kept. A count, never a reason to doubt
    the sample, so nothing here raises; ``0`` for a log that cannot be read.
    """
    count = 0
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if '"event"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get(FREEZE_EVENT_KEY) == RESUME_EVENT:
                    count += 1
    except OSError:
        return 0
    return count


def _rank_raw(api: ApiToken) -> int:
    """Rank within the returned top-k: number of alternatives strictly more likely.

    Equals the raw-distribution rank whenever the sampled token is inside the
    top-k; otherwise it is the lower bound ``k`` (the token was below every
    returned alternative).
    """
    return sum(1 for _, lp in api.top_logprobs if lp > api.logprob)


def _entropy_raw_top20(api: ApiToken) -> float:
    probs = [math.exp(lp) for _, lp in api.top_logprobs]
    if not any(tok == api.token for tok, _ in api.top_logprobs):
        probs.append(math.exp(api.logprob))
    return entropy_nats(probs)


def _optional_float(row: Mapping[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    f = float(value)
    return None if math.isnan(f) else f


#: How far below zero the engine's float32 sum may land for a distribution
#: that is one token in all but rounding; such a value is read as 0.0.
CHOICE_ENTROPY_TOLERANCE = 1e-6


def _choice_entropy(row: Mapping[str, Any]) -> float | None:
    """``choice_entropy`` of the row, ``None`` when the row has none.

    qr-sampler sums ``-q ln q`` in float32, so a distribution renormalised to a
    hair above 1 can give a value a rounding error below zero; that is 0.0.
    """
    value = _optional_float(row, "choice_entropy")
    if value is not None and -CHOICE_ENTROPY_TOLERANCE <= value < 0:
        return 0.0
    return value


def _optional_int(row: Mapping[str, Any], key: str) -> int | None:
    value = row.get(key)
    return None if value is None else int(value)


def _top_entries(row: Mapping[str, Any]) -> list[TopEntry] | None:
    raw = row.get("top_entries")
    if raw is None:
        return None
    return [(int(tok), float(p)) for tok, p in raw]


def _degraded_record(
    sample_ref: str,
    index: int,
    api: ApiToken,
    *,
    timestamp_ns: int,
    session_id: str | None,
    window: Window,
) -> Tier0Record:
    return Tier0Record(
        sample_ref=sample_ref,
        token_index=index,
        token_id=token_id_from_api_token(api.token),
        logprob=api.logprob,
        rank_raw=_rank_raw(api),
        entropy_raw_top20=_entropy_raw_top20(api),
        timestamp_ns=timestamp_ns,
        session_id=session_id,
        window=window,
    )


def _engine_record(
    sample_ref: str,
    index: int,
    row: Mapping[str, Any],
    api: ApiToken | None,
    *,
    session_id: str | None,
    window: Window,
) -> Tier0Record:
    if api is None and row.get("logprob") is None:
        raise AcquisitionError(
            f"{sample_ref}[{index}]: engine record has no raw logprob and no API logprobs were given"
        )
    logprob = float(row["logprob"]) if row.get("logprob") is not None else float(api.logprob)  # type: ignore[union-attr]
    p_post = _optional_float(row, "token_prob")
    return Tier0Record(
        sample_ref=sample_ref,
        token_index=index,
        token_id=int(row["token_id"]),
        logprob=logprob,
        rank_raw=_rank_raw(api) if api is not None else int(row.get("rank_raw", row["token_rank"])),
        p_post=p_post,
        rank_post=_optional_int(row, "token_rank"),
        n_candidates=_optional_int(row, "num_candidates"),
        entropy_raw_top20=(
            _entropy_raw_top20(api) if api is not None else float(row.get("entropy_raw_top20", 0.0))
        ),
        temperature=_optional_float(row, "temperature_used"),
        min_p=_optional_float(row, "min_p_used"),
        u=_optional_float(row, "u_value"),
        cdf_lo=_optional_float(row, "cdf_lo"),
        cdf_hi=_optional_float(row, "cdf_hi"),
        top_entries=_top_entries(row),
        timestamp_ns=int(row["timestamp_ns"]),
        session_id=session_id,
        window=window,
        is_fallback=(
            None if row.get("entropy_is_fallback") is None else bool(row["entropy_is_fallback"])
        ),
        # Optional: a log written before qr-sampler reported it has no key, and
        # the record then has no value (it is never computed here). The log's
        # only entropy: ``entropy_post`` is not filled from it or from anything.
        choice_entropy=_choice_entropy(row),
        **_server_fields(row),
    )


#: Token-log keys (spec 5.6) copied as text into the record of the same name.
SERVER_TEXT_FIELDS: tuple[str, ...] = (
    "entropy_device",
    "conditioning",
    "keying",
    "ref_kind",
    "ref_applied",
    "ref_fingerprint",
)
#: Token-log keys copied as numbers.
SERVER_FLOAT_FIELDS: tuple[str, ...] = (
    "sample_mean",
    "ref_mean",
    "ref_se",
    "z_frozen",
    "z_sliding",
)
SERVER_INT_FIELDS: tuple[str, ...] = ("ref_window", "ref_fill")


def _server_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """What the entropy server reported for one token, as far as the row carries it.

    A key the row does not have, and a ``null``, stay unset, so a record built
    from an older log keeps the shape it always had.
    """
    out: dict[str, Any] = {}
    for key in SERVER_TEXT_FIELDS:
        if row.get(key) is not None:
            out[key] = str(row[key])
    for key in SERVER_FLOAT_FIELDS:
        value = _optional_float(row, key)
        if value is not None:
            out[key] = value
    for key in SERVER_INT_FIELDS:
        number = _optional_int(row, key)
        if number is not None:
            out[key] = number
    return out


def _non_finite(record: Tier0Record) -> list[str]:
    """Names of the record's fields that hold NaN or an infinity."""
    bad: list[str] = []
    for name, value in record.model_dump().items():
        if isinstance(value, float):
            if not math.isfinite(value):
                bad.append(name)
        elif name == "top_entries" and any(not math.isfinite(p) for _, p in value or ()):
            bad.append(name)
    return bad


def build_records(
    sample_ref: str,
    api_logprobs_chunks: Iterable[Any],
    engine_log_path: Path | None = None,
    *,
    timestamp_ns: int = 0,
    session_id: str | None = None,
    window: Window = "unsupervised",
    expect: LogExpectation | None = None,
) -> list[Tier0Record]:
    """Records for one generation; every failure is an :class:`AcquisitionError`.

    See :func:`_build_records` for the arguments. A value outside what a record
    allows, a field of the wrong type and a number that is not finite all raise
    ``AcquisitionError`` here, with a message that names the field and never
    quotes the value.
    """
    try:
        records = _build_records(
            sample_ref,
            api_logprobs_chunks,
            engine_log_path,
            timestamp_ns=timestamp_ns,
            session_id=session_id,
            window=window,
            expect=expect,
        )
    except AcquisitionError:
        raise
    except ValidationError as err:
        fields = sorted({str(e["loc"][0]) for e in err.errors() if e.get("loc")})
        raise AcquisitionError(
            f"{sample_ref}: a token record does not validate ({', '.join(fields) or 'record'})"
        ) from err
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as err:
        raise AcquisitionError(
            f"{sample_ref}: token records could not be built ({type(err).__name__})"
        ) from err
    for record in records:
        bad = _non_finite(record)
        if bad:
            raise AcquisitionError(
                f"{sample_ref}[{record.token_index}]: a value that is not finite in "
                f"{', '.join(bad)}"
            )
    return records


def _build_records(
    sample_ref: str,
    api_logprobs_chunks: Iterable[Any],
    engine_log_path: Path | None = None,
    *,
    timestamp_ns: int = 0,
    session_id: str | None = None,
    window: Window = "unsupervised",
    expect: LogExpectation | None = None,
) -> list[Tier0Record]:
    """Records for one generation from the API logprobs and, when given, the engine log.

    Args:
        sample_ref: The join key (also the engine ``request_id``).
        api_logprobs_chunks: ``TokenLogprob`` objects or ``as_record()`` dicts in
            generation order (may be empty only on the engine path when the
            engine log carries ``logprob`` itself).
        engine_log_path: DEP-1 file for this request; ``None`` ⇒ degraded path.
        timestamp_ns: Timestamp stamped on every record on the degraded path
            (the API carries none per token); ignored when the engine log is used.
        session_id, window: Supervised-mode tags inherited by every record.
        expect: What the request asked of the engine; the log is compared with
            it (the engine path only). ``None`` checks nothing but the layout.

    Raises:
        AcquisitionError: Malformed source; a layout this reader does not read
            (:func:`log_version_problem`); a log that contradicts ``expect``;
            or an engine log with fewer tokens than the API returned (the
            harness taints the sample rather than guessing an alignment). A
            log with more rows than the reply is normal and is cut to the
            reply's length.
    """
    api = normalise_api_tokens(api_logprobs_chunks)
    if engine_log_path is None:
        return [
            _degraded_record(
                sample_ref, i, tok, timestamp_ns=timestamp_ns, session_id=session_id, window=window
            )
            for i, tok in enumerate(api)
        ]
    log = read_engine_log(engine_log_path)
    problem = log_version_problem(log.header)
    if problem is not None:
        raise AcquisitionError(f"{sample_ref}: {problem}")
    rows = log.rows
    if api and len(rows) < len(api):
        raise AcquisitionError(
            f"{sample_ref}: engine log has {len(rows)} tokens but the API returned {len(api)}"
        )
    if api and len(rows) > len(api):
        # The engine keeps sampling for a few steps after the token that ends
        # the reply, until the stop reaches it, and discards those tokens. The
        # log records every sampled position, so it runs past the reply. Rows
        # are indexed by position: the first len(api) are the reply's tokens.
        rows = rows[: len(api)]
    if expect is not None:
        _check_expectation(sample_ref, log, rows, expect)
    return [
        _engine_record(
            sample_ref, i, row, api[i] if api else None, session_id=session_id, window=window
        )
        for i, row in enumerate(rows)
    ]


__all__ = [
    "ENGINE_LOG_REQUIRED",
    "ENTROPY_RAW_TOP20_LABEL",
    "FREEZE_EVENT",
    "FREEZE_EVENT_KEY",
    "HEADER_EVENT",
    "RESUME_EVENT",
    "SUPPORTED_LOG_VERSIONS",
    "AcquisitionError",
    "ApiToken",
    "EngineLog",
    "FreezeSummary",
    "LogExpectation",
    "LogHeader",
    "MissingLogprobError",
    "build_records",
    "engine_log_path",
    "log_version_problem",
    "normalise_api_tokens",
    "parse_engine_log",
    "read_engine_log",
    "read_freezes",
    "read_resumes",
]
