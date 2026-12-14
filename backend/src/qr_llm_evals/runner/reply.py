"""One reply: its request, its stream, the fallback rule, its token records, its score, and the storing of it.

Cut out of :mod:`qr_llm_evals.runner.orchestrator` (audit P-2): each function is a method of
:class:`~qr_llm_evals.runner.orchestrator.Orchestrator` moved whole, with ``orch`` for ``self``;
the class keeps a method of the same name that calls it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE, SERVER_DRAWN
from qr_llm_evals.client.cancel import CancelToken
from qr_llm_evals.client.metrics import PREEMPTIONS_TOTAL, fetch_metrics
from qr_llm_evals.client.openai_client import (
    Completion,
    UpstreamError,
)
from qr_llm_evals.client.sse import MalformedFrameError
from qr_llm_evals.models.envelope import (
    attempt_request_id,
    build_envelope,
    build_request_body,
    request_seed,
)
from qr_llm_evals.models.provenance import provenance_fields
from qr_llm_evals.models.providers import profile_for
from qr_llm_evals.models.schema import Arm
from qr_llm_evals.runner.entropy_probe import (
    EntropyStatus,
    _probe_bad,
)
from qr_llm_evals.runner.repair import FLAG_DETAIL_MAX
from qr_llm_evals.runner.sample import (
    SampleJob,
    SampleOutcome,
    TokenFallback,
    _asked_for_token_log,
    _DeltaCoalescer,
    _entropy_devices,
    _log_id,
    _qr_overrides,
    _wait_for_file,
    priority_of,
    request_class_of,
    sample_tps,
)
from qr_llm_evals.runner.scoring import TASK_SCORER, score_reply
from qr_llm_evals.runner.tasks import (
    messages_hash,
    prompt_preview,
)
from qr_llm_evals.store.artifacts import encode_line
from qr_llm_evals.store.schema import (
    FinishReason,
    GenerationRow,
    GenerationWindow,
    Provenance,
    ResultFlag,
    Taint,
    Timing,
    Usage,
)
from qr_llm_evals.tier0.acquire import (
    AcquisitionError,
    LogExpectation,
    MissingLogprobError,
    build_records,
    engine_log_path,
    read_resumes,
)
from qr_llm_evals.tier0.records import records_to_rows
from qr_llm_evals.tier0.schema import Tier0Record

if TYPE_CHECKING:
    from qr_llm_evals.runner.orchestrator import Orchestrator

logger = logging.getLogger("qr_llm_evals.runner")


def _set_aside_counts(orch: Orchestrator, arm_id: str, card_id: str) -> dict[str, int]:
    """Replies set aside per sample of ``(arm, card)``; ``_set_aside_lock`` is held."""
    counts = orch._set_aside.get((arm_id, card_id))
    if counts is None:
        counts = orch._set_aside[(arm_id, card_id)] = orch.store.set_aside_counts(arm_id, card_id)
    return counts


def _next_attempt(orch: Orchestrator, job: SampleJob) -> int:
    """Which completed reply of the sample comes next, counted from 1.

    One more than the replies of it that were set aside, in this sitting
    or an earlier one: a resume does not give a sample more replies than
    the rule allows.
    """
    if not orch.fallback_rule:
        return 1
    with orch._set_aside_lock:
        done = orch._set_aside_counts(job.arm.id, job.card.id).get(job.sample_ref, 0)
    return min(done + 1, rc.REPLY_ATTEMPTS)


def _generate(
    orch: Orchestrator, job: SampleJob, tags: tuple[GenerationWindow, str | None]
) -> SampleOutcome:
    """The sample's reply: generated again for as long as the fallback rule sets one aside.

    Only this sample of this arm is generated again, never another arm's
    reply to the prompt, and what decides it is the fallback marks of the
    reply's token records (``_token_fallback``), never its text or a
    score. The caller holds the request slot throughout and the stream
    takes no other sample meanwhile, so a new reply adds no stream to the
    engine or to the cards. A host pause does not
    interrupt it: the sample was started. An abort, a check stop or an
    error elsewhere does, and the sample then has no reply and is planned
    again when the run is resumed.
    """
    attempt = orch._next_attempt(job)
    while True:
        outcome = orch._dispatch(job, tags, attempt=attempt)
        if not outcome.set_aside:
            return outcome
        if not orch._may_go_on():
            return SampleOutcome(
                finish_reason="abort", completed=False, aborted=orch.control.aborted
            )
        attempt += 1


def _dispatch(
    orch: Orchestrator,
    job: SampleJob,
    tags: tuple[GenerationWindow, str | None],
    *,
    attempt: int = 1,
) -> SampleOutcome:
    arm, model, card, ctx = job.arm, job.model, job.card, job.ctx
    sample_ref = job.sample_ref
    window, session_id = tags
    client = orch._client_for(model)
    messages = job.task.build_messages(job.item, job.told)
    qr_overrides = _qr_overrides(card, job.item) if model.provider == "qr_server" else None
    profile = profile_for(model.provider) if model.provider != "qr_server" else None
    body = build_request_body(
        arm,
        model,
        ctx,
        messages,
        priority=priority_of(window, orch.config.priority, orch.config.session_priority),
        overrides=qr_overrides,
        profile=profile,
        top_logprobs=orch._top_logprobs,
        token_log=bool(orch.config.token_log_dir),
        conditioning=orch.study.conditioning,
        request_class=request_class_of(window),
        # A reply generated in place of one that was set aside has an id, and
        # so a token log, of its own.
        request_id=attempt_request_id(sample_ref, attempt, run_id=orch.store.run_id),
    )
    envelope: Mapping[str, Any] = (
        build_envelope(arm, ctx, qr_overrides, conditioning=orch.study.conditioning)
        if model.provider == "qr_server"
        else {}
    )
    qr_seed = (
        request_seed(arm, ctx, orch.study.conditioning) if model.provider == "qr_server" else None
    )
    is_qr = model.provider == "qr_server"

    orch._emit(
        "sample.started",
        sample_ref=sample_ref,
        arm_id=arm.id,
        card_id=card.id,
        prompt_preview=prompt_preview(messages),
        window=window,
        **({"attempt": attempt} if attempt > 1 else {}),
    )
    before = orch._probe.probe() if is_qr else None
    started = orch.clock()
    t0 = orch.perf()
    coalescer = _DeltaCoalescer(orch.sink.emit, sample_ref, orch.perf)
    taints: list[Taint] = []
    error_text: str | None = None
    # The harness's own name for what went wrong. Flags and halts carry
    # this, never the upstream text that the taint's detail may hold.
    cause: str | None = None
    completion: Completion
    with orch.control.in_flight() as cancel:
        try:
            completion = client.generate(
                body, on_delta=lambda c: coalescer.absorb(c, orch.clock), cancel=cancel
            )
        except UpstreamError as err:
            completion = Completion(finish_reason="error")
            error_text = f"{type(err).__name__}: {err}"
            cause = f"HTTP {err.status}"
        except httpx.HTTPError as err:
            completion = Completion(finish_reason="error")
            error_text = f"{type(err).__name__}: {err}"
            cause = type(err).__name__
        except MalformedFrameError as err:
            completion = Completion(finish_reason="error")
            error_text = str(err)
            cause = rc.CAUSE_MALFORMED_FRAME
    coalescer.flush()
    finished = orch.clock()
    elapsed = orch.perf() - t0
    after = orch._probe.probe() if is_qr else None

    cancelled = completion.cancelled or cancel.cancelled
    if error_text is None and not cancelled and completion.finish_reason is None:
        # The engine never said why it stopped, so what arrived cannot be
        # told from a reply that was cut off. Not a completed sample.
        error_text = "the stream ended without a finish reason"
        cause = rc.CAUSE_NO_FINISH_REASON
    finish_reason = orch._finish_reason(completion, cancel, error_text)
    completed = finish_reason in rc.COMPLETED_FINISH_REASONS
    if finish_reason == "error" and cause is None:
        cause = rc.CAUSE_UNMAPPED_FINISH
    if error_text is not None:
        # The text may quote an upstream error body, and a body may repeat
        # the key it was sent. It is stored and sent as an event, so the
        # run's keys are taken out first (AGENTS.md invariant 3).
        error_text = orch.secrets.redact(error_text)
        taints.append(
            Taint(sample_ref=sample_ref, kind="stream_error", detail=error_text, at=finished)
        )

    # Token records come before the provenance: a record that says the
    # engine drew from its fallback source must withhold the quantum label.
    findings: list[rc.Finding] = []
    tier0_records: list[Tier0Record] = []
    if completed:
        findings.extend(rc.generation_findings(completion.text, finish_reason))
        tier0_records = orch._tier0(
            job, completion, body, finished, session_id, window, taints, findings
        )
    counter_delta, degraded, last_source = orch._entropy_verdict(
        arm, before, after, sample_ref, finished, taints, completed=completed
    )
    fallback = orch._token_fallback(
        arm,
        tier0_records,
        counter_delta,
        sample_ref,
        finished,
        taints,
        completed=completed,
        attempt=attempt if orch.fallback_rule else None,
    )
    set_aside = fallback.verdict == "set_aside"
    provenance = Provenance.model_validate(
        provenance_fields(
            arm,
            model,
            envelope,
            qr_seed=qr_seed,
            pipeline_pinned=is_qr,
            determinism_tier=orch.config.determinism_tier,
            engine_fallback_delta=fallback.off_source,
            engine_degraded=degraded,
            engine_last_source=last_source,
            entropy_devices=_entropy_devices(tier0_records),
            fallback_share=fallback.share,
        )
    )
    usage = orch._usage(completion)
    resumes = orch._resumes(job, body)
    tps = sample_tps(usage.completion_tokens, elapsed)
    row = GenerationRow(
        sample_ref=sample_ref,
        arm_id=arm.id,
        card_id=card.id,
        prompt_id=ctx.prompt_id,
        epoch=ctx.epoch,
        told_condition=job.told,
        messages_hash=messages_hash(messages),
        output=completion.text,
        thinking=completion.thinking or None,
        finish_reason=finish_reason,
        usage=usage,
        provenance=provenance,
        timing=Timing(
            started=started,
            first_token=coalescer.first_token_at,
            finished=finished,
            tps=tps,
        ),
        session_id=session_id,
        window=window,
        qr_seed=qr_seed,
        request_id=str(body.get("request_id") or sample_ref),
        resumes=resumes,
        attempt=attempt if set_aside or attempt > 1 else None,
        set_aside=True if set_aside else None,
    )
    if set_aside:
        return orch._store_set_aside(
            job,
            row,
            tier0_records,
            probe_before_bad=is_qr and arm.source in SERVER_DRAWN and _probe_bad(before),
        )
    score_row: dict[str, Any] | None = None
    if completed:
        score_row, score_cause = orch._score(
            job, completion, finish_reason, tier0_records, findings
        )
        cause = cause or score_cause
    flags = [
        ResultFlag(
            sample_ref=sample_ref,
            kind=finding.kind,
            phase=finding.phase,
            card_id=card.id,
            arm_id=arm.id,
            detail=orch.secrets.redact(finding.detail)[:FLAG_DETAIL_MAX],
            count=finding.count,
            at=finished,
        )
        for finding in findings
    ]
    # Everything of the sample is encoded once before anything is appended,
    # so a value that cannot be written leaves no half-written sample. The
    # token records and the score row were checked where they were built.
    for record in (*taints, row, *flags):
        encode_line(record)

    with orch._store_lock:
        # Taints first: a crash after this point cannot leave a completed
        # row whose taint is missing.
        for taint in taints:
            orch.store.append_taint(taint)
        orch.store.append_generation(row)
        if tier0_records:
            orch.store.append_tier0(arm.id, card.id, records_to_rows(tier0_records))
        orch.store.append_flags(flags)
        # The score row last: it says the sample was stored whole. A
        # completed row without one is finished when the run is resumed
        # (runner/repair.py).
        if score_row is not None:
            orch.store.append_score(arm.id, card.id, TASK_SCORER, score_row)
        # Fed under the same lock, so the Breaker sees samples in stored order.
        trip = orch._breaker.feed_generation(
            rc.GenerationOutcome(
                arm_id=arm.id,
                card_id=card.id,
                prompt_id=ctx.prompt_id,
                sample_ref=sample_ref,
                finish_reason=finish_reason,
                taints=frozenset(taint.kind for taint in taints),
                flags=frozenset(flag.kind for flag in flags),
                has_reasoning=bool(completion.thinking),
                probe_before_bad=is_qr and arm.source in SERVER_DRAWN and _probe_bad(before),
                cause=cause,
            )
        )
    if finish_reason == "error":
        if error_text is None:
            # The provider ended the reply for a reason the harness does not
            # map. No taint, and not a sample ``unfinished`` counts as missing.
            with orch._unmapped_lock:
                orch._unmapped.setdefault((arm.id, card.id), set()).add(sample_ref)
        else:
            orch._incomplete_refs.append(sample_ref)
    for taint in taints:
        orch._emit("taint", **taint.model_dump(mode="json"))
    orch._emit(
        "sample.finished",
        sample_ref=sample_ref,
        finish_reason=finish_reason,
        tokens=usage.completion_tokens,
        tps=tps,
        provenance=provenance.model_dump(mode="json"),
        flags=[{"kind": flag.kind, "detail": flag.detail, "count": flag.count} for flag in flags],
    )
    orch._note_trip(trip)
    return SampleOutcome(
        finish_reason=finish_reason,
        completed=completed,
        aborted=finish_reason == "abort",
        taints=taints,
        generation=row,
        flags=flags,
        cause=cause,
    )


def _finish_reason(
    completion: Completion, cancel: CancelToken, error_text: str | None
) -> FinishReason:
    """``stop`` and ``length`` are the two ends of a completed reply.

    An upstream reason the harness does not map (a content filter, a tool
    call) is stored as ``error`` without a taint, as it always was.
    """
    if error_text is not None:
        return "error"
    if completion.cancelled or cancel.cancelled:
        return "abort"
    if completion.finish_reason == "length":
        return "length"
    if completion.finish_reason == "stop":
        return "stop"
    return "error"


def _usage(completion: Completion) -> Usage:
    raw = completion.usage or {}
    details = raw.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    completion_tokens = raw.get("completion_tokens")
    if not isinstance(completion_tokens, int):
        completion_tokens = len(completion.logprobs)
    return Usage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(completion_tokens),
        reasoning_tokens=int(reasoning) if isinstance(reasoning, int) else None,
    )


def _entropy_verdict(
    orch: Orchestrator,
    arm: Arm,
    before: EntropyStatus | None,
    after: EntropyStatus | None,
    sample_ref: str,
    at: datetime,
    taints: list[Taint],
    *,
    completed: bool = True,
) -> tuple[int, bool, str | None]:
    """``(counter_delta, degraded, last_source)`` of the engine's entropy check around the sample.

    ``counter_delta`` is the rise of the engine's count of fallbacks. It is
    one number for the whole engine, so it says nothing about which reply
    fell back: :meth:`_token_fallback` decides whether it taints this one.
    The ``qrng_degraded`` taint is written here.

    An attempt that did not complete gets the numbers for its row and no
    entropy taint. The row is out of the analysis for having no completed
    reply, and a taint left behind by the failed attempt would go on
    excluding the sample after it was tried again and succeeded.
    """
    if before is None and after is None:
        if arm.source in SERVER_DRAWN:
            if completed:
                taints.append(
                    Taint(
                        sample_ref=sample_ref,
                        kind="qrng_degraded",
                        detail="entropy server health probe unavailable; sample withheld",
                        at=at,
                    )
                )
            return 0, True, None
        return 0, False, None
    delta = 0
    if before is not None and after is not None:
        delta = max(0, after.fallback_count - before.fallback_count)
    degraded = any(s.currently_degraded or not s.rpc_ok for s in (before, after) if s)
    latest = after if after is not None else before
    last_source = latest.source_type if latest is not None else None
    if degraded and arm.source in SERVER_DRAWN and completed:
        taints.append(
            Taint(
                sample_ref=sample_ref,
                kind="qrng_degraded",
                detail="engine reported the entropy server currently_degraded during the sample",
                at=at,
            )
        )
    return delta, degraded, last_source


def _store_set_aside(
    orch: Orchestrator,
    job: SampleJob,
    row: GenerationRow,
    records: Sequence[Tier0Record],
    *,
    probe_before_bad: bool,
) -> SampleOutcome:
    """Keep a reply the fallback rule set aside, and count it for the entropy rule.

    The row and its token records are stored apart from the sample's
    files. Nothing else is written for it: no taint (it would go on
    excluding the sample after a later reply was kept), no flag and no
    score (the reply is not the sample's, and the rule must not have read
    it). The Breaker is told, under the lock that orders what it sees.
    """
    arm, ctx = job.arm, job.ctx
    encode_line(row)
    with orch._store_lock:
        orch.store.append_set_aside(row, records_to_rows(records))
        with orch._set_aside_lock:
            counts = orch._set_aside_counts(arm.id, job.card.id)
            counts[row.sample_ref] = counts.get(row.sample_ref, 0) + 1
        trip = orch._breaker.feed_generation(
            rc.GenerationOutcome(
                arm_id=arm.id,
                card_id=job.card.id,
                prompt_id=ctx.prompt_id,
                sample_ref=row.sample_ref,
                finish_reason=row.finish_reason,
                probe_before_bad=probe_before_bad,
                set_aside=True,
            )
        )
    share = row.provenance.fallback_share
    logger.warning(
        "sample %s: reply %s was set aside, %s of its token records are off the arm's source",
        row.sample_ref,
        row.attempt,
        f"{share:.1%}" if share is not None else "some",
        extra={
            "event": "sample.set_aside",
            "run_id": orch.store.run_id,
            "sample_ref": row.sample_ref,
            "attempt": row.attempt,
        },
    )
    orch._emit(
        "sample.finished",
        sample_ref=row.sample_ref,
        finish_reason=row.finish_reason,
        tokens=row.usage.completion_tokens,
        tps=row.timing.tps,
        provenance=row.provenance.model_dump(mode="json"),
        flags=[],
        set_aside={"attempt": row.attempt, "fallback_share": share},
    )
    orch._note_trip(trip)
    return SampleOutcome(
        finish_reason=row.finish_reason,
        completed=False,
        aborted=False,
        generation=row,
        set_aside=True,
    )


def _token_fallback(
    arm: Arm,
    records: Sequence[Tier0Record],
    counter_delta: int,
    sample_ref: str,
    at: datetime,
    taints: list[Taint],
    *,
    completed: bool = True,
    attempt: int | None = None,
) -> TokenFallback:
    """What the sample's token records say about its entropy source (invariant 2).

    Returns the count of tokens that were not drawn from the arm's source,
    which the provenance records and which withholds the quantum label,
    and writes the ``engine_fallback`` taint where one is due.

    A sample that has the engine's token records is judged by them alone
    (``cards/result_checks.entropy_tally``): the tokens the engine marked
    as drawn from its fallback source and, on a quantum arm, the tokens
    whose record names no card of the entropy server. The engine's count
    of fallbacks is not read for it. That count is one number for the
    whole engine: it rises for a fallback of another arm's reply or of a
    person who chats, and tainted samples that had none.

    ``attempt`` is the number of this completed reply of the sample in a
    run that goes by the fallback rule, and ``None`` in one that does not.
    Under the rule the verdict is ``rc.fallback_verdict``: a reply within
    the share is kept without a taint, one over it is set aside (the
    caller stores it apart and generates again), and only the last reply
    the sample may get is tainted for being over. Without the rule any
    token off the source taints the sample, as it did before.

    A sample without such records (the API's log-probabilities, which say
    nothing about the source) keeps the count's verdict in every run: any
    rise while it was generated taints it, and it is never set aside.
    """
    tally = rc.entropy_tally(
        ((r.is_fallback, r.entropy_device, r.keying) for r in records),
        quantum=arm.source == QUANTUM_SOURCE,
    )
    if tally is None:
        detail = f"engine fallback_count rose by {counter_delta} during the sample"
        found = TokenFallback(off_source=counter_delta)
        tainted = counter_delta > 0
    elif attempt is None or not completed:
        detail = tally.detail
        found = TokenFallback(off_source=tally.off_source)
        tainted = tally.off_source > 0
    else:
        verdict = rc.fallback_verdict(tally, attempt)
        detail = (
            f"{tally.detail}; that is more than {rc.FALLBACK_SHARE_PERCENT}% of them, in "
            f"reply {attempt} of {rc.REPLY_ATTEMPTS}"
        )
        found = TokenFallback(
            off_source=tally.off_source,
            share=tally.share if tally.off_source else None,
            verdict=verdict,
        )
        tainted = verdict == "excluded"
    if tainted and completed:
        taints.append(Taint(sample_ref=sample_ref, kind="engine_fallback", detail=detail, at=at))
    return found


def _expects_engine_log(orch: Orchestrator) -> bool:
    """True when the run's record says its token records come from the engine log."""
    return (orch._tier0_source or orch.run_record.tier0_source) == "engine_log"


def _tier0(
    orch: Orchestrator,
    job: SampleJob,
    completion: Completion,
    body: Mapping[str, Any],
    finished: datetime,
    session_id: str | None,
    window: GenerationWindow,
    taints: list[Taint],
    findings: list[rc.Finding],
) -> list[Tier0Record]:
    """Token records of a completed sample, with the taint or flags they imply.

    A sample that asked for a token log and has none, in a run recorded as
    ``engine_log``, gets no records and a ``tier0_missing`` flag: records
    from the API's log-probabilities would use another kind of token id
    than the rest of the run. A token without a log-probability does the
    same. Whatever else is wrong with the sources is a ``stateless_row``
    taint. In every case the reply, its score and its judgement stand.
    """
    asked = _asked_for_token_log(body)
    log_path: Path | None = None
    if asked and orch.config.token_log_dir:
        candidate = engine_log_path(Path(orch.config.token_log_dir), _log_id(body, job))
        # The engine creates the file when the request starts and flushes a
        # row per token, so it is normally complete by now; the short wait
        # covers a slow shared filesystem.
        if _wait_for_file(candidate, orch.config.token_log_wait_s):
            log_path = candidate
    if asked and log_path is None and orch._expects_engine_log():
        findings.append(
            rc.Finding("tier0_missing", "the request asked for a token log and none arrived")
        )
        return []
    if not completion.logprobs and log_path is None:
        return []
    try:
        records = build_records(
            job.sample_ref,
            completion.logprobs,
            log_path,
            timestamp_ns=int(finished.timestamp() * 1_000_000_000),
            session_id=session_id,
            window=window,
            # The log must be of the lane and the draw size the request
            # asked for; a log that says otherwise taints the sample.
            expect=LogExpectation.of_request(body.get("vllm_xargs")),
        )
    except MissingLogprobError as err:
        findings.append(rc.Finding("tier0_missing", str(err)))
        return []
    except AcquisitionError as err:
        taints.append(
            Taint(
                sample_ref=job.sample_ref,
                kind="stateless_row",
                detail=orch.secrets.redact(str(err)),
                at=finished,
            )
        )
        return []
    outside = rc.u_outside_bracket((r.u, r.cdf_lo, r.cdf_hi) for r in records)
    if outside is not None:
        findings.append(outside)
    return records


def _resumes(orch: Orchestrator, job: SampleJob, body: Mapping[str, Any]) -> int | None:
    """The resume rows of the sample's token log; ``None`` when there are none.

    The engine preempted the reply and added it again. Counted, nothing
    more: no taint, no flag, nothing generated again (invariant 11).
    """
    if not (_asked_for_token_log(body) and orch.config.token_log_dir):
        return None
    path = engine_log_path(Path(orch.config.token_log_dir), _log_id(body, job))
    if not path.is_file():
        return None
    return read_resumes(path) or None


def _engine_preemptions(orch: Orchestrator) -> int | None:
    """The engine's ``vllm:num_preemptions_total`` now; ``None`` when it cannot be read."""
    found = fetch_metrics(orch.config.vllm_origin, transport=orch._transport)
    return None if found is None else found.count(PREEMPTIONS_TOTAL)


def _note_preemptions(orch: Orchestrator) -> None:
    """Add how far the engine's preemption count moved in this sitting to the run.

    A count over the whole engine, people's replies included, and a
    caution of the health summary: no rule reads it. A counter that went
    down was restarted with the engine, and its value is what it counted
    since.
    """
    start, orch._preemptions_at_start = orch._preemptions_at_start, None
    now = orch._engine_preemptions() if start is not None else None
    if start is None or now is None:
        return
    moved = now - start if now >= start else now
    with orch._store_lock:
        orch.run_record = orch.store.update_run(
            lambda stored: stored.model_copy(
                update={"engine_preemptions": (stored.engine_preemptions or 0) + moved}
            )
        )


def _score(
    orch: Orchestrator,
    job: SampleJob,
    completion: Completion,
    finish_reason: str,
    tier0_records: Sequence[Tier0Record],
    findings: list[rc.Finding],
) -> tuple[dict[str, Any], str | None]:
    """The sample's score row, and the scorer's failure by name when it failed.

    The scorer is told why the reply ended (``finish_reason``), so that it
    gives no value for what a reply cut at its token limit did not reach.
    It is not told the arm (``runner.tasks.blind_sample``).
    """
    return score_reply(
        job.task,
        sample_ref=job.sample_ref,
        prompt_id=job.ctx.prompt_id,
        epoch=job.ctx.epoch,
        item=job.item,
        told=job.told,
        text=completion.text,
        thinking=completion.thinking or None,
        finish_reason=finish_reason,
        tier0_records=tier0_records,
        findings=findings,
        redact=orch.secrets.redact,
    )
