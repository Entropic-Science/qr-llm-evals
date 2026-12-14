"""The text of every notice, as plain functions of plain values.

A notice says what the harness knows and nothing else: the stop's own
sentence and recovery text come from the stored halt, the label from the
catalogue (``cards/result_checks.py``), the counts from the run's progress.
No function here reads a file, a clock or a setting, and none takes a reply,
a prompt or a key, so a notice cannot carry one.

Every body ends with what the reader has to do. Nothing in a notice promises
that the harness does anything by itself: a stopped run stays paused until
its host resumes it (AGENTS.md invariants 6 and 11).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from qr_llm_evals.cards.result_checks import STOP_RULES

SUBJECT_PREFIX = "[qr-llm-evals]"


@dataclass(frozen=True, slots=True)
class RunFacts:
    """What a notice says about the run it is about."""

    run_id: str
    study_id: str
    #: Completed and planned samples, as the run's progress records them.
    done: int
    total: int
    #: The run page in the web app.
    link: str


@dataclass(frozen=True, slots=True)
class Notice:
    subject: str
    body: str


def _subject(text: str) -> str:
    return f"{SUBJECT_PREFIX} {text}"


def _progress(run: RunFacts) -> str:
    if run.total <= 0:
        return "Progress: no sample is recorded yet."
    return f"Progress: {run.done} of {run.total} samples have a completed reply."


def _tally(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{name}: {count}" for name, count in values.items())


def _header(run: RunFacts) -> list[str]:
    return [f"Run:   {run.run_id}", f"Study: {run.study_id}", f"Page:  {run.link}"]


def halt_notice(run: RunFacts, halt: Mapping[str, Any]) -> Notice:
    """A check stopped the run. ``halt`` is the stored halt, dumped."""
    rule = str(halt.get("rule", ""))
    spec = STOP_RULES.get(rule)
    label = spec.label if spec is not None else rule
    where = str(halt.get("phase", ""))
    if halt.get("scope_id"):
        where += f", {halt.get('scope')} {halt.get('scope_id')}"
    lines = [
        "A check stopped this run. It takes no new work, the requests that were under way",
        "finish and are stored, and the run is then paused. Nothing was deleted and the run",
        "does not go on by itself.",
        "",
        *_header(run),
        "",
        f"Check: {label} ({rule})",
        f"When:  {halt.get('at', '')}",
        f"Where: {where}",
        "",
        "What the check saw:",
        str(halt.get("sentence", "")),
    ]
    counts = halt.get("counts") or {}
    causes = halt.get("causes") or {}
    refs: Sequence[Any] = halt.get("sample_refs") or ()
    if counts:
        lines += ["", f"Counts: {_tally(counts)}"]
    if causes:
        lines += [f"Causes: {_tally(causes)}"]
    if refs:
        lines += ["Samples: " + ", ".join(str(ref) for ref in refs)]
    lines += [
        "",
        _progress(run),
        "",
        "What Resume does after this stop:",
        str(halt.get("recovery", "")),
        "",
        "To go on: find the cause and fix it outside the harness, open the run page, wait",
        "until the run is shown as paused, and press Resume in the browser that launched the",
        "run. The setup guide, 'When a check stops a run', says where to look for each check.",
    ]
    return Notice(_subject(f"Run {run.run_id} stopped: {label}"), "\n".join(lines) + "\n")


def complete_notice(run: RunFacts) -> Notice:
    lines = [
        "This run is complete: generation and judging are done.",
        "",
        *_header(run),
        "",
        _progress(run),
        "",
        "The run page shows its health summary.",
    ]
    return Notice(_subject(f"Run {run.run_id} is complete"), "\n".join(lines) + "\n")


def needs_keys_notice(run: RunFacts) -> Notice:
    lines = [
        "This run stopped because a key it needs is missing: a provider key or the judge key.",
        "What was generated and judged is kept.",
        "",
        *_header(run),
        "",
        _progress(run),
        "",
        "To go on: open the run page in the browser that launched the run, enter the key and",
        "press Resume. The server keeps no key, so it cannot go on by itself.",
    ]
    return Notice(_subject(f"Run {run.run_id} needs a key"), "\n".join(lines) + "\n")


def failed_notice(run: RunFacts, error_class: str) -> Notice:
    """The run ended on an error the harness did not expect. Only the class is named."""
    lines = [
        "This run ended on an error the harness did not expect and is not running any more.",
        "What was generated and judged is kept.",
        "",
        *_header(run),
        "",
        f"Error class: {error_class}",
        _progress(run),
        "",
        "The server's journal has the full error. The run page shows the state the run was",
        "left in; a run that was left aborted cannot be resumed.",
    ]
    return Notice(_subject(f"Run {run.run_id} ended on an error"), "\n".join(lines) + "\n")


def orphaned_notice(run: RunFacts, *, needs_keys: bool) -> Notice:
    """The backend started and found this run unfinished: the process that ran it is gone."""
    todo = (
        "enter the run's keys again (the server kept none) and press Resume"
        if needs_keys
        else "press Resume"
    )
    lines = [
        "The server was restarted while this run was not finished. The run is not running",
        "any more. What was generated and judged is kept, and a reply that was being",
        "generated at that moment is tried again after Resume.",
        "",
        *_header(run),
        "",
        _progress(run),
        "",
        f"To go on: open the run page in the browser that launched the run and {todo}.",
        "The run does not go on by itself.",
    ]
    return Notice(
        _subject(f"Run {run.run_id} was interrupted by a restart"), "\n".join(lines) + "\n"
    )


def quota_notice(run: RunFacts, *, used: int, limit: int) -> Notice:
    lines = [
        "This run is paused because the token quota of the account that launched it is used up.",
        "",
        *_header(run),
        "",
        f"Quota: {used} of {limit} tokens used.",
        _progress(run),
        "",
        "To go on: an administrator raises the quota, then the host presses Resume on the run",
        "page. Resume is refused while the quota is used up.",
    ]
    return Notice(
        _subject(f"Run {run.run_id} paused: token quota used up"), "\n".join(lines) + "\n"
    )


@dataclass(frozen=True, slots=True)
class ApprovalFacts:
    """What a notice about a request for an admin's approval says."""

    approval_id: str
    #: start, resume, abort or withdraw.
    action: str
    run_id: str
    study_id: str
    study_title: str | None
    kind: str
    #: The username of the account that asked.
    requester: str
    note: str
    #: The study's estimated generated tokens on the shared engine.
    estimate_tokens: int | None
    #: For a resume, the open stops: each its rule and the sentence the harness wrote.
    stops: tuple[str, ...]
    #: The run page and the admin page of the web app.
    run_link: str
    admin_link: str


_APPROVAL_VERBS = {
    "start": "start",
    "resume": "resume after a stop",
    "abort": "abort",
    "withdraw": "withdraw",
}


def approval_request_notice(request: ApprovalFacts) -> Notice:
    """To the admins: somebody asks to be allowed an action on a run."""
    verb = _APPROVAL_VERBS.get(request.action, request.action)
    lines = [
        f"{request.requester} asks an admin's approval to {verb} a run.",
        "",
        f"Request: {request.approval_id}",
        f"Run:     {request.run_id} ({request.kind})",
        f"Study:   {request.study_title or request.study_id} ({request.study_id})",
        f"Page:    {request.run_link}",
    ]
    if request.estimate_tokens is not None:
        lines.append(f"Estimate: {request.estimate_tokens:,} generated tokens on the engine.")
    if request.stops:
        lines += ["", "Open stops:", *(f"  {stop}" for stop in request.stops)]
    lines += [
        "",
        "Reason given:",
        request.note or "(none)",
        "",
        f"Approve or refuse it on {request.admin_link}. Nothing happens until you answer, and",
        "an approval does nothing by itself: the user presses the button afterwards.",
    ]
    return Notice(_subject(f"Approval asked: {verb} run {request.run_id}"), "\n".join(lines) + "\n")


def approval_answer_notice(
    request: ApprovalFacts, *, approved: bool, decision_note: str, expires_at: str | None
) -> Notice:
    """To the user who asked: the admin's answer."""
    verb = _APPROVAL_VERBS.get(request.action, request.action)
    answer = "approved" if approved else "refused"
    lines = [
        f"An admin {answer} your request to {verb} run {request.run_id}.",
        "",
        f"Request: {request.approval_id}",
        f"Study:   {request.study_title or request.study_id}",
        f"Page:    {request.run_link}",
        "",
        "The admin's note:",
        decision_note or "(none)",
        "",
    ]
    if approved:
        lines.append(
            f"Press the button on the run page to {verb}. The approval holds until {expires_at}."
        )
    else:
        lines.append("Nothing changes for the run. You can ask again from the run page.")
    return Notice(
        _subject(f"Request {answer}: {verb} run {request.run_id}"), "\n".join(lines) + "\n"
    )


def trial_notice(host: str) -> Notice:
    """The one mail of ``python -m qr_llm_evals.notify test``."""
    lines = [
        "This is a test notice of the qr-llm-evals harness.",
        "",
        f"It was sent from {host} with `python -m qr_llm_evals.notify test`. If you read it,",
        "the relay, the login and the sender address work, and notices about runs will reach",
        "this address.",
    ]
    return Notice(_subject("Test notice"), "\n".join(lines) + "\n")


def box_notice(
    host: str,
    *,
    new: Mapping[str, str],
    still: Mapping[str, str],
    recovered: Sequence[str],
) -> Notice:
    """The box watchdog found something new, or something it reported is in order again.

    ``new`` and ``still`` map the name of a check to what it found.
    """
    lines = [f"The watchdog on {host} looked at the harness, the engine and the disk."]
    if new:
        lines += ["", "New problems:"] + [f"- {name}: {detail}" for name, detail in new.items()]
    if recovered:
        lines += ["", "In order again:"] + [f"- {name}" for name in recovered]
    if still:
        lines += ["", "Still a problem:"] + [
            f"- {name}: {detail}" for name, detail in still.items()
        ]
    if new:
        lines += [
            "",
            "A run that was running is stopped by its own checks or by the restart, and is",
            "resumed by its host on the run page. Nothing is restarted, resumed or deleted by",
            "the watchdog. This notice is sent once; the next one says when it is in order again.",
        ]
    if new:
        subject = f"{host}: {', '.join(new)} not in order"
    else:
        subject = f"{host}: {', '.join(recovered)} in order again"
    return Notice(_subject(subject), "\n".join(lines) + "\n")


__all__ = [
    "SUBJECT_PREFIX",
    "ApprovalFacts",
    "Notice",
    "RunFacts",
    "approval_answer_notice",
    "approval_request_notice",
    "box_notice",
    "complete_notice",
    "failed_notice",
    "halt_notice",
    "needs_keys_notice",
    "orphaned_notice",
    "quota_notice",
    "trial_notice",
]
