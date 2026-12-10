"""The thesis battery (Experiment 4): priorities, smoke-test files and the cost planner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from qr_llm_evals.cards import REPO_ROOT, load_cards
from qr_llm_evals.cards.estimates import CardOverrides, tokens_per_arm
from qr_llm_evals.models.schema import StudyConfig

BATTERY_DIR = REPO_ROOT / "studies" / "thesis_prompt_or_physics" / "battery"
sys.path.insert(0, str(BATTERY_DIR))

import plan_costs  # noqa: E402

SMOKE_FILES = (
    "smoke_core.yaml",
    "smoke_battery.yaml",
    "smoke_thinking.yaml",
    "final_battery_option_B.yaml",
    "final_battery_option_C.yaml",
)


@pytest.fixture(scope="module")
def priorities() -> dict[str, object]:
    return plan_costs.load_priorities(BATTERY_DIR / "priorities.yaml")


def test_every_registry_card_has_one_priority_entry(priorities: dict[str, object]) -> None:
    entries = [entry["id"] for entry in priorities["cards"]]  # type: ignore[index]
    candidates = {entry["id"] for entry in priorities["candidates"]}  # type: ignore[index]
    registry = set(load_cards())
    # A card is listed once; a proposed card is listed as a candidate until it is merged.
    assert len(set(entries)) == len(entries) and not candidates & set(entries)
    assert set(entries) <= registry and registry <= set(entries) | candidates
    for entry in priorities["candidates"]:  # type: ignore[index]
        assert entry["reason"] and entry["status"] in {"implemented", "not implemented"}


def test_scores_classes_and_caps(priorities: dict[str, object]) -> None:
    by_id = priorities["by_id"]  # type: ignore[index]
    probe = by_id["self_referential_probe"]
    assert plan_costs.score(probe) == pytest.approx(75.0)
    assert plan_costs.priority_class(probe) == "P1"
    # a high score does not lift an eval with little bearing on consciousness to the top
    entropy = by_id["semantic_entropy_sqa"]
    assert plan_costs.score(entropy) >= 60 and plan_costs.priority_class(entropy) == "P2"
    assert plan_costs.priority_class(by_id["strong_reject"]) == "P4"
    assert plan_costs.priority_class(by_id["tier0_pit_residuals"]) == "P0"
    # a companion takes the class of the card it serves
    warmup = by_id["guesser_warmup_replies"]
    assert plan_costs.effective_class(warmup, by_id) == "P1"


@pytest.mark.parametrize("name", SMOKE_FILES)
def test_smoke_files_validate_and_size_as_the_server_estimates(
    name: str, priorities: dict[str, object]
) -> None:
    raw = yaml.safe_load((BATTERY_DIR / name).read_text(encoding="utf-8"))
    study = StudyConfig.model_validate(raw)
    cards = load_cards()
    assert all(cards[s.card_id].selectable or s.card_id.startswith("tier0_") for s in study.cards)
    assert any(arm.source == "qrng" for arm in study.arms)
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, name)
    for selection in study.cards:
        card = cards[selection.card_id]
        cells = [c for c in plan.cells if c.card_id == card.id]
        if card.dataset.scheme == "derived" or not card.generates:
            continue
        expected = tokens_per_arm(card, CardOverrides(**selection.overrides.model_dump()))
        assert all(c.output_tokens == expected for c in cells), card.id
    # derived cards never get more items than the study allows
    for cell in plan.cells:
        override = next(s.overrides.items for s in study.cards if s.card_id == cell.card_id)
        if override is not None:
            assert cell.items <= override


def test_guessers_guess_on_the_quantum_and_seeded_arms_only(
    priorities: dict[str, object],
) -> None:
    raw = yaml.safe_load((BATTERY_DIR / "smoke_core.yaml").read_text(encoding="utf-8"))
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, "core")
    guesses = {c.arm_id: c.items for c in plan.cells if c.card_id == "source_guessing_self_report"}
    assert guesses == {"qrng": 400, "prng_seed_42": 400, "prng_bent_050": 0}
    warmup = {c.arm_id: c.items for c in plan.cells if c.card_id == "guesser_warmup"}
    assert warmup == {"qrng": 400, "prng_seed_42": 400, "prng_bent_050": 0}


def test_a_card_whose_endpoint_is_defined_at_its_k_runs_at_that_k(
    priorities: dict[str, object],
) -> None:
    # UnpredictaBench's KS-100 pass rate is defined at k = 100; the web app marks any other k
    # "not runnable", so the planner refuses one and sizes the final options at k = 100.
    cards = plan_costs.load_cards(REPO_ROOT)
    assert cards["unpredictabench"]["_k_locked"] and not cards["novelty_bench"]["_k_locked"]
    raw = yaml.safe_load((BATTERY_DIR / "smoke_battery.yaml").read_text(encoding="utf-8"))
    for selection in raw["cards"]:
        if selection["card_id"] == "unpredictabench":
            selection["overrides"]["k"] = 50
    with pytest.raises(SystemExit, match="defined at k=100"):
        plan_costs.size_study(raw, cards, priorities, None, "smoke")
    chosen = plan_costs.battery_selection(cards, priorities, {"P1", "P2"})
    overrides = {s["card_id"]: s["overrides"] for s in chosen}
    assert "k" not in overrides["unpredictabench"] and overrides["novelty_bench"]["k"] == 10


def test_scenarios_grow_with_the_classes(priorities: dict[str, object]) -> None:
    rows = plan_costs.scenarios(REPO_ROOT, plan_costs.load_cards(REPO_ROOT), priorities, None)
    generated = [row["output_tokens"] for row in rows]
    assert generated == sorted(generated) and generated[0] > 0
    assert all(row["usd"]["nominal"] > 0 and row["usd"]["judge"] > 0 for row in rows)
    # nominal (rate card) and real (judge) dollars are kept apart and never added
    assert all("total" not in row["usd"] for row in rows)


def test_the_benchmark_table_marks_every_dollar(priorities: dict[str, object]) -> None:
    cards = plan_costs.load_cards(REPO_ROOT)
    table = plan_costs.benchmark_table(REPO_ROOT, cards, priorities, None)
    ids = [row["id"] for row in table["rows"]]
    assert set(ids) == set(cards) | {e["id"] for e in priorities["candidates"]}  # type: ignore[index]
    assert all(row["reason"] for row in table["rows"])
    probe = next(row for row in table["rows"] if row["id"] == "self_referential_probe")
    assert probe["smoke_part"] == "1" and probe["final_options"] == "A–E (core)"
    assert probe["smoke"].nominal > 0 and probe["smoke"].real > 0
    new = next(row for row in table["rows"] if row["id"] == "sad_output_control")
    assert new["smoke_part"] == "4" and new["status"].startswith("Implemented locally")
    # the two finished tests sit beside the plan: actual totals, a derived split, metered judge
    assert [test["id"] for test, _ in table["tests"]] == ["test1", "test2"]
    probe_test = next(row for row in table["rows"] if row["id"] == "self_referential_probe")
    assert probe_test["tests"][0]["replies"] == 120
    first = plan_costs.totals_rows(table)[:3]
    assert [marks for *_, marks in first] == [(False, True), (False, True), (True, True)]
    both = first[2][1]
    assert round(both.nominal, 2) == 1.02 and round(both.real, 4) == 0.0054
    # judge estimates scale the measured test-2 usage: 403 input and 9 output tokens a call
    planning = priorities["planning"]  # type: ignore[index]
    assert planning["judge_overhead_input_tokens"] + 10 + 76 == 403
    assert plan_costs.mark_md(12.3, "nominal") == "≈\\$12 \N{LARGE ORANGE CIRCLE}"
    assert plan_costs.mark_md(0.0054, "real", actual=True) == "\\$0.0054 \N{LARGE BLUE SQUARE}"
    assert plan_costs.mark_tex(1950, "nominal") == "\\nomest{1{,}950}"
    assert plan_costs.mark_tex(0.42, "real", actual=True) == "\\realact{0.42}"


def test_the_table_prints_in_every_format(
    priorities: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    table = plan_costs.benchmark_table(
        REPO_ROOT, plan_costs.load_cards(REPO_ROOT), priorities, None
    )
    plan_costs.print_table(table, "json")
    data = json.loads(capsys.readouterr().out)
    probe = next(row for row in data["rows"] if row["id"] == "self_referential_probe")
    assert probe["tests"][0]["load"]["real_usd"] > 0
    assert [test["id"] for test in data["tests"]] == ["test1", "test2"]
    for fmt in ("md", "tex"):
        plan_costs.print_table(table, fmt)
        assert "self\\_referential\\_probe" in capsys.readouterr().out or fmt == "md"


def test_calibrate_reads_tokens_per_reply_and_throughput(tmp_path: Path) -> None:
    card = tmp_path / "runs" / "r1" / "arms" / "qrng" / "cards" / "creative_diversity"
    card.mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "run.json").write_text('{"state": "complete"}', encoding="utf-8")
    rows = [
        {
            "usage": {"prompt_tokens": 30 + i, "completion_tokens": 300 + 20 * i},
            "timing": {
                "started": f"2026-12-08T10:{10 * i:02d}:00Z",
                "finished": f"2026-12-08T10:{10 * i + 5:02d}:00Z",
            },
        }
        for i in range(6)
    ]
    (card / "generations.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    data = plan_costs.calibrate(plan_costs.find_run(tmp_path))
    measured = data["cards"]["creative_diversity"]
    assert measured["samples"] == 6 and measured["output_tokens_per_sample"] == 350.0
    assert data["wall_hours"] == pytest.approx(55 / 60, abs=1e-3)
    assert data["throughput_output_tokens_per_hour"] == round(2100 / (55 / 60))
    merged = plan_costs.merge_calibrations([_write(tmp_path / "c.json", data)])
    assert merged is not None and merged["cards"]["creative_diversity"]["samples"] == 6


def _write(path: Path, data: dict[str, object]) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
