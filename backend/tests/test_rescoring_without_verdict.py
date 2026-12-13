"""A reply the eval's verifier gave no verdict on is scored when the run is resumed (audit R-10).

``livecodebench`` hands a reply's program to a sandbox service. While that
service is down, every reply is stored with ``verifier_status: unavailable``
and no value. Such a row is not a score: the reply was never scored, so
scoring it later is not scoring a stored reply again (AGENTS.md invariant 11).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import run_check_helpers as h
from qr_llm_evals.runner.repair import scored_refs
from stub_engine import StubEngine

DOWN = {"verifier_status": "unavailable: FileNotFoundError", "answer_valid": 1, "pass_at_1": None}
UP = {"verifier_status": "available", "answer_valid": 1, "pass_at_1": 1}


def _last_rows(rs: Any) -> dict[str, dict[str, Any]]:
    return {str(row["sample_ref"]): row for row in rs.score_rows("qrng", h.CARD, "task")}


def test_a_row_without_a_verdict_is_not_a_score_and_the_reply_is_scored_later(
    tmp_path: Path,
) -> None:
    config, cards = h.study(seeded=0), {h.CARD: h.card(judged=False)}
    rs = h.run_store(tmp_path, config)
    outage = h.orchestrator(rs, config, cards, StubEngine())
    h.with_task(outage, cards[h.CARD], score=lambda sample: dict(DOWN))
    # Every reply is unparsed, which pauses the run or lets a short one finish: both are fine.
    assert outage.run().state in {"paused", "complete"}

    done = rs.completed_refs("qrng", h.CARD)
    assert done and all(row == {"sample_ref": ref, **DOWN} for ref, row in _last_rows(rs).items())
    assert scored_refs(rs, "qrng", h.CARD) == set(), "no reply of the outage counts as scored"

    asked: list[str] = []

    def score(sample: dict[str, Any]) -> dict[str, Any]:
        asked.append(f"{sample['prompt_id']}/{sample['epoch']}/{sample['told']}")
        return dict(UP)

    engine = StubEngine()
    back = h.orchestrator(h.reopen(rs), config, cards, engine)
    h.with_task(back, cards[h.CARD], score=score)
    jobs = back.plan_arm(config.arms[0], repair=True)

    # Each completed reply was scored once more, and nothing was generated again for it.
    assert len(asked) == len(done) == len(set(asked))
    assert not {job.sample_ref for job in jobs} & done
    assert all(row == {"sample_ref": ref, **UP} for ref, row in _last_rows(rs).items())
    assert scored_refs(rs, "qrng", h.CARD) == done
    # The stored replies are the ones that were scored: no new generation row.
    assert rs.completed_refs("qrng", h.CARD) == done

    # A second planning finds every reply scored and asks nothing.
    asked.clear()
    again = h.orchestrator(h.reopen(rs), config, cards, StubEngine())
    h.with_task(again, cards[h.CARD], score=score)
    again.plan_arm(config.arms[0], repair=True)
    assert asked == []
