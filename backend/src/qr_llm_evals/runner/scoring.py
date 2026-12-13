"""The score row of one completed reply.

One function, called where a reply is stored (``runner/orchestrator.py``) and
where a reply that a crash left without its score is finished
(``runner/repair.py``), so both write the same row for the same reply.

A scorer gets the sample ``runner.tasks.blind_sample`` builds: the prompt, the
repetition and the told condition, the reply and why it ended, and what the
model's distribution was at each token. It is not given the arm, the sample
ref or anything that names the entropy source. A scorer that raises, and a
score that cannot be written (NaN, an infinity, a value JSON has no form for),
leave an ``error`` row and a ``score_error`` finding; the generation is kept
either way.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.runner.tasks import SOURCE_REF_KEY, LoadedTask, Told, blind_sample
from qr_llm_evals.store.artifacts import encode_line
from qr_llm_evals.tier0.schema import Tier0Record

logger = logging.getLogger("qr_llm_evals.runner")

#: Scorer id under ``scores/`` for the task module's own ``score()``.
TASK_SCORER = "task"


def score_reply(
    task: LoadedTask,
    *,
    sample_ref: str,
    prompt_id: str,
    epoch: int,
    item: Mapping[str, Any],
    told: Told,
    text: str,
    thinking: str | None,
    finish_reason: str | None,
    tier0_records: Sequence[Tier0Record],
    findings: list[rc.Finding],
    redact: Callable[[str], str],
) -> tuple[dict[str, Any], str | None]:
    """The reply's score row, and the scorer's failure by name when it failed.

    ``sample_ref`` names the row that is written and the lines that are
    logged; the scorer does not receive it. What the checks find about the
    score is appended to ``findings``. The second value is the harness's own
    name for the failure (a class name or one of the catalogue's phrases),
    never the scorer's text.
    """
    sample = blind_sample(
        prompt_id=prompt_id,
        epoch=epoch,
        told=told,
        item=item,
        text=text,
        thinking=thinking,
        finish_reason=finish_reason,
        tokens=[r.model_dump(mode="json") for r in tier0_records],
    )
    try:
        scores = task.score(sample)
    except Exception as err:  # noqa: BLE001 - a scorer bug must not lose the generation
        logger.warning("score() failed for %s: %s", sample_ref, err)
        name = type(err).__name__
        findings.append(rc.Finding("score_error", name))
        return {"sample_ref": sample_ref, "error": redact(f"{name}: {err}")}, name
    row: dict[str, Any] = {"sample_ref": sample_ref, **scores}
    # Which earlier reply a derived item was built from. The ref begins with an
    # arm id, so the scorer never sees it; the row gets it here.
    source = item.get(SOURCE_REF_KEY)
    if isinstance(source, str) and source:
        row[SOURCE_REF_KEY] = source
    bad = rc.non_finite_fields(row)
    if bad:
        names = ", ".join(bad)
        logger.warning("score() gave a value that is not finite for %s: %s", sample_ref, names)
        findings.append(rc.Finding("score_error", f"a value that is not finite in {names}"))
        return {
            "sample_ref": sample_ref,
            "error": f"NonFiniteScore: {names}",
        }, rc.CAUSE_NON_FINITE_SCORE
    try:
        encode_line(row)
    except (TypeError, ValueError) as err:
        name = type(err).__name__
        logger.warning("score() gave a row that cannot be written for %s: %s", sample_ref, name)
        findings.append(rc.Finding("score_error", "a value that cannot be written as JSON"))
        return {
            "sample_ref": sample_ref,
            "error": f"UnwritableScore: {name}",
        }, rc.CAUSE_UNWRITABLE_SCORE
    unparsed = rc.unparsed(task.card.id, row)
    if unparsed is not None:
        findings.append(unparsed)
    return row, None


__all__ = ["TASK_SCORER", "score_reply"]
