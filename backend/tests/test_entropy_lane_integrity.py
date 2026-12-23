"""tier0_entropy_lane_integrity: the battery on synthetic lane records.

Records are built with the real Tier0Record model; only the fields the battery
reads (u, sample_mean, entropy_device) vary.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from qr_llm_evals.tier0 import endpoints
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import TokenTable

_MODULE = Path(__file__).resolve().parents[2] / "evals" / "tier0_entropy_lane_integrity" / "task.py"
_spec = importlib.util.spec_from_file_location("tier0_entropy_lane_integrity_task", _MODULE)
assert _spec is not None and _spec.loader is not None
task = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task)

N = 2000


def _records(
    us: list[float], device: str, *, means: list[float] | None = None
) -> list[Tier0Record]:
    return [
        Tier0Record(
            sample_ref=f"r{i}",
            token_index=i,
            token_id=100 + (i % 50),
            logprob=-0.5,
            rank_raw=1,
            entropy_raw_top20=0.3,
            timestamp_ns=1_700_000_000_000_000_000 + i,
            u=u,
            sample_mean=(
                means[i] if means is not None else 127.0 + np.random.default_rng(i).uniform(-40, 40)
            ),
            entropy_device=device,
        )
        for i, u in enumerate(us)
    ]


def _clean_us(seed: int, n: int = N) -> list[float]:
    return [float(v) for v in np.random.default_rng(seed).random(n)]


def test_clean_lanes_pass():
    arms = {
        "qrng": _records(_clean_us(1), "firefly-0"),
        "prng": _records(_clean_us(2), "pcg-control"),
    }
    table = task.score_from_tier0(arms)
    assert table["entropy_lane_pass"] == 1
    assert table["flagged_lanes"] == []
    assert table["entropy_lane_dup_pairs"] == []


def test_periodic_uniforms_flag_the_autocorr_lane():
    pattern = np.random.default_rng(7).random(60)
    periodic = [float(v) for v in np.tile(pattern, N // 60)]
    arms = {"qrng": _records(periodic, "card-a"), "prng": _records(_clean_us(3), "ctl")}
    table = task.score_from_tier0(arms)
    assert table["entropy_lane_pass"] == 0
    assert "qrng/card-a" in table["flagged_lanes"]
    row = next(r for r in table["lanes"] if r["lane"] == "qrng/card-a")
    assert any(f.startswith("autocorr_z") for f in row["flags"])
    assert row["z_lag"] % 60 == 0


def test_dead_lane_constant_uniforms_is_caught():
    dead = [0.5] * N
    arms = {
        "qrng": _records(dead, "card-dead", means=[128.0] * N),
        "prng": _records(_clean_us(4), "ctl"),
    }
    table = task.score_from_tier0(arms)
    assert table["entropy_lane_pass"] == 0
    row = next(r for r in table["lanes"] if r["lane"] == "qrng/card-dead")
    assert "byte_mean_collapsed" in row["flags"]
    assert "spectral_flatness" in row["flags"]


def test_shared_stream_across_lanes_is_a_duplicate_smoking_gun():
    shared = _clean_us(9)
    arms = {"qrng": _records(shared, "card-x"), "prng": _records(shared, "ctl-suspect")}
    table = task.score_from_tier0(arms)
    assert table["entropy_lane_pass"] == 0
    assert table["entropy_lane_dup_pairs"] == [["prng/ctl-suspect", "qrng/card-x"]]


def test_short_lanes_are_reported_insufficient_not_flagged():
    arms = {"qrng": _records(_clean_us(5, 40), "card-new")}
    table = endpoints.entropy_lane_table(arms, tier0_source="engine_log")
    # ChatGPT review A3: no qualifying lane is *unassessed*, never a PASS.
    assert table["entropy_lane_pass"] is None
    assert table["verdict"] == "unassessed"
    assert table["coverage"] == {"lanes": 1, "qualified_lanes": 0}
    row = table["lanes"][0]
    assert row["verdict"] == "insufficient"
    assert not row["flags"]


def test_empty_audit_is_unassessed_not_a_pass():
    # ChatGPT review A3: zero observations must not certify integrity.
    table = endpoints.entropy_lane_table({}, tier0_source="engine_log")
    assert table["available"] is True
    assert table["entropy_lane_pass"] is None
    assert table["verdict"] == "unassessed"


def test_mean_only_lane_does_not_crash_the_cross_lane_check():
    # ChatGPT review B6: a lane built from sample_mean records without any
    # u must not KeyError in the E4 pair loop, and stays no_uniforms.
    arms = {
        "qrng": _records(_clean_us(6), "firefly-0"),
        "prng": [
            Tier0Record(
                sample_ref=f"m{i}",
                token_index=i,
                token_id=100 + (i % 50),
                logprob=-0.5,
                rank_raw=1,
                entropy_raw_top20=0.3,
                timestamp_ns=1_700_000_000_000_000_000 + i,
                sample_mean=127.0,
                entropy_device="silent-card",
            )
            for i in range(10)
        ],
    }
    table = endpoints.entropy_lane_table(arms, tier0_source="engine_log")
    row = next(r for r in table["lanes"] if r["lane"] == "prng/silent-card")
    assert row["verdict"] == "no_uniforms"
    assert table["entropy_lane_pass"] == 1  # the one auditable lane is clean


def test_same_named_devices_across_arms_are_not_flagged():
    # ChatGPT review B4: identical streams on the *same* device name across
    # arms are the frozen study's common-random-numbers design, not a fault.
    us = _clean_us(7)
    arms = {"qrng": _records(us, "seeded-control"), "prng": _records(us, "seeded-control")}
    table = endpoints.entropy_lane_table(arms, tier0_source="engine_log")
    assert table["entropy_lane_dup_pairs"] == []
    assert table["entropy_lane_pass"] == 1
    # But the identical stream on *differently* named devices is still a fault.
    arms = {"qrng": _records(us, "device-a"), "prng": _records(us, "device-b")}
    table = endpoints.entropy_lane_table(arms, tier0_source="engine_log")
    assert table["entropy_lane_dup_pairs"] == [["prng/device-b", "qrng/device-a"]]
    assert table["entropy_lane_pass"] == 0


def test_the_module_is_the_card_protocol_surface():
    from qr_llm_evals.cards import load_cards
    from qr_llm_evals.runner.tasks import load_task_module

    card = load_cards()["tier0_entropy_lane_integrity"]
    loaded = load_task_module(card)
    for fn in ("build_items", "build_messages", "score", "score_from_tier0"):
        assert hasattr(loaded.module, fn)
    assert loaded.module.build_items() == []
    assert loaded.module.score({}) == {}
    with pytest.raises(RuntimeError):
        loaded.module.build_messages({})
    assert math.isclose(endpoints.SF_IDEAL, math.exp(-0.5772156649015329))


def test_bonferroni_threshold_is_two_sided():
    # |z| reads both tails: one test at alpha=0.05 is the 97.5% quantile,
    # and a 1000-test battery must sit above 4.0, not at the one-tail 3.24.
    assert math.isclose(endpoints._bonferroni_z(1), 1.959_964, abs_tol=1e-3)
    assert endpoints._bonferroni_z(1000) > 4.0


def test_discrete_u_collisions_across_lanes_do_not_flag():
    # u = Phi(byte mean) is discrete: independent lanes with a coarse grid
    # collide on single values constantly. Only consecutive runs (E4) flag.
    rng = np.random.default_rng(11)
    lane_a = [round(float(v), 3) for v in rng.random(N)]
    lane_b = [round(float(v), 3) for v in rng.random(N)]
    assert len(set(lane_a) & set(lane_b)) > 100  # single matches are plentiful
    arms = {"qrng": _records(lane_a, "grid-a"), "prng": _records(lane_b, "grid-b")}
    table = task.score_from_tier0(arms)
    assert table["entropy_lane_dup_pairs"] == []
    assert table["entropy_lane_pass"] == 1


def test_replayed_buffer_inside_one_lane_is_caught():
    rng = np.random.default_rng(13)
    buffer = [float(v) for v in rng.random(100)]
    us = [float(v) for v in rng.random(600)] + buffer + [float(v) for v in rng.random(600)] + buffer
    arms = {"qrng": _records(us, "card-buffer"), "prng": _records(_clean_us(14), "ctl")}
    table = task.score_from_tier0(arms)
    row = next(r for r in table["lanes"] if r["lane"] == "qrng/card-buffer")
    assert "replay_within_lane" in row["flags"]
    assert table["entropy_lane_pass"] == 0


def test_execute_wires_the_table_from_archived_records(tmp_path):
    # Copilot finding: score_from_tier0 needs a production caller. execute()
    # must turn archived engine-log token records into an available table.
    from qr_llm_evals.analysis.endpoints import AnalysisData, execute
    from qr_llm_evals.cards import load_cards
    from qr_llm_evals.cards.loader import REPO_ROOT
    from qr_llm_evals.cards.statistical_plan import StatisticalPlan
    from qr_llm_evals.models.schema import StudyConfig

    raw = yaml.safe_load((REPO_ROOT / "studies/study1.yaml").read_text(encoding="utf-8"))
    raw["cards"] = [{"card_id": "tier0_entropy_lane_integrity"}]
    plan = StatisticalPlan.from_config(StudyConfig.model_validate(raw), load_cards())
    arms = sorted({arm for c in plan.contrasts for arm in (*c.a, *c.b)})
    table_key = "tier0_entropy_lane_integrity--entropy_lane_pass"
    assert table_key in {f"{e.card_id}--{e.endpoint}" for e in plan.endpoints}

    streams = {
        arm: TokenTable.from_records(_records(_clean_us(20 + index), f"device-{index}"))
        for index, arm in enumerate(arms)
    }
    data = AnalysisData(
        run_dir=tmp_path,
        tier0_source="engine_log",
        scores={},
        tier0={"tier0_entropy_lane_integrity": streams},
        questionnaires=[],
    )
    tables = execute(data, plan)
    table = tables[table_key]
    assert table["available"] is True
    assert table["special"]["entropy_lane_pass"] == 1
    assert len(table["special"]["lanes"]) == len(arms)
    assert all(row.get("available") for row in table["comparisons"])
