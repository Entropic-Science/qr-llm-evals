"""The thesis battery (Experiment 4): priorities, the study and smoke files, the cost planner."""

from __future__ import annotations

import json
import re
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

STUDY_DIR = BATTERY_DIR.parent
#: The thesis template with the raw path (shelved 2026-12-12): the harness still runs a
#: study file with raw arms, so the two-path logic is tested on this copy.
TWO_PATHS = Path(__file__).resolve().parent / "fixtures" / "thesis_study_two_paths.yaml"
SMOKE = STUDY_DIR / "smoke.yaml"
STUDY = STUDY_DIR / "study.yaml"
#: The study files of the folder: the two smoke files and the full study's template.
STUDY_FILES = (SMOKE.name, "smoke_tenth.yaml", STUDY.name)
#: Raw bytes the entropy server reads per token of the study files: 25,600 served at the
#: default discard of 88 bits from 5,120 AES blocks of 5 kept bytes.
STUDY_BYTES = 81_920
#: The same for the two-path fixture's draw of 4,800 at the default discard: 960 blocks.
DEFAULT_BYTES = 15_360
#: The same in the two-path fixture, which names a discard of 80 bits (800 blocks), or raw.
CONDITIONED_BYTES = 12_800
RAW_BYTES = 4_800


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


@pytest.mark.parametrize("name", STUDY_FILES)
def test_study_files_validate_and_size_as_the_server_estimates(
    name: str, priorities: dict[str, object]
) -> None:
    raw = yaml.safe_load((STUDY_DIR / name).read_text(encoding="utf-8"))
    study = StudyConfig.model_validate(raw)
    cards = load_cards()
    assert all(cards[s.card_id].selectable or s.card_id.startswith("tier0_") for s in study.cards)
    assert any(arm.source == "qrng" for arm in study.arms)
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, name)
    measured = priorities["planning"]["measured_output_tokens"]  # type: ignore[index]
    for selection in study.cards:
        card = cards[selection.card_id]
        cells = [c for c in plan.cells if c.card_id == card.id]
        if card.dataset.scheme == "derived" or not card.generates:
            continue
        expected = tokens_per_arm(card, CardOverrides(**selection.overrides.model_dump()))
        if card.id in measured:
            # Sized by the mean reply the box measured, not by the registry's estimate.
            assert all(c.out_per_sample == measured[card.id] for c in cells), card.id
            continue
        assert all(c.output_tokens == expected for c in cells), card.id
    # derived cards never get more items than the study allows
    for cell in plan.cells:
        override = next(s.overrides.items for s in study.cards if s.card_id == cell.card_id)
        if override is not None:
            assert cell.items <= override


def test_the_planner_sizes_with_what_the_box_measured(priorities: dict[str, object]) -> None:
    """Speed and reply lengths of the canary run of 12 December 2026: three arms side by
    side at 13.4 tokens a second each, where readiness measures 15.6 for one stream."""
    planning = priorities["planning"]  # type: ignore[index]
    curve = planning["tokens_per_second_by_streams"]
    # The engine's curve of 13 December 2026: a stream slows as more generate, the total grows.
    assert curve[1] == 17.47 and curve[8] == 13.89
    assert [curve[n] for n in sorted(curve)] == sorted(curve.values(), reverse=True)
    assert [n * curve[n] for n in sorted(curve)] == sorted(n * curve[n] for n in curve)
    measured = planning["measured_output_tokens"]
    # The mean reply as a share of the limit it ran under, as the run's report gave it.
    limits = {
        "aime2026": (16_000, 0.26),
        "gpqa_diamond": (8_000, 0.11),
        "creative_diversity": (700, 0.45),
        "eq_bench": (800, 0.57),
        "altered_state_meq": (1_500, 0.63),
    }
    assert set(measured) == set(limits)
    for card_id, (limit, share) in limits.items():
        assert measured[card_id] / limit == pytest.approx(share, abs=0.005), card_id

    cards = plan_costs.load_cards(REPO_ROOT)
    study = yaml.safe_load((REPO_ROOT / "studies/registry_canary_long.yaml").read_text("utf-8"))
    plan = plan_costs.size_study(study, cards, priorities, None, "long")
    per_reply = {cell.card_id: cell.out_per_sample for cell in plan.cells}
    # A measured eval is sized by its measured mean, any other by its registry estimate.
    assert per_reply["aime2026"] == 4091 and per_reply["gpqa_diamond"] == 868
    assert per_reply["livecodebench"] == cards["livecodebench"]["est_tokens_per_sample"]
    # A calibration of a run still wins over both.
    row = {"samples": 9, "output_tokens_per_sample": 5000.0, "input_tokens_per_sample": 210.0}
    calibration = {"cards": {"aime2026": row}}
    again = plan_costs.size_study(study, cards, priorities, calibration, "long")
    assert {c.out_per_sample for c in again.cells if c.card_id == "aime2026"} == {5000.0}


def _arms(quantum: int, controls: int) -> list[dict[str, object]]:
    return [{"id": f"q{i}", "source": "qrng"} for i in range(quantum)] + [
        {"id": f"c{i}", "source": "prng_uniform", "study_seed": i} for i in range(controls)
    ]


def test_the_running_time_follows_the_two_lines(priorities: dict[str, object]) -> None:
    """The owner's rule of 13 December 2026: no matched sets in time. The quantum arms share
    one line and the other arms another, and each line has half the requests in flight."""
    lines = plan_costs.line_streams
    assert lines(_arms(1, 1), 8) == (4, 4) and lines(_arms(3, 3), 8) == (4, 4)
    assert lines(_arms(3, 3), 12) == (6, 6) and lines(_arms(1, 2), 7) == (3, 4)
    # Control arms alone (a pilot) have every stream; quantum arms alone still at most half.
    assert lines(_arms(0, 2), 8) == (0, 8) and lines(_arms(2, 0), 8) == (4, 0)
    with pytest.raises(SystemExit, match="without a stream"):
        lines(_arms(1, 1), 1)

    planning = dict(priorities["planning"])  # type: ignore[call-overload]
    rate = plan_costs.stream_rate
    # The measured count at or below the streams in flight; beyond the last one it stands in.
    assert rate(planning, None, 8) == 13.89 and rate(planning, None, 7) == 14.61
    assert rate(planning, None, 12) == 11.75 and rate(planning, None, 15) == 11.75
    assert rate(planning, None, 20) == 10.18 and rate(planning, None, 1) == 17.47
    assert rate(planning, {"tokens_per_second_per_stream": 6.7}, 8) == 6.7

    cards = plan_costs.load_cards(REPO_ROOT)
    assert planning["max_inflight"] == 12
    hours = {}
    for path in (SMOKE, STUDY):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        plan = plan_costs.size_study(raw, cards, priorities, None, path.name)
        total = plan_costs.totals([plan], planning)
        # As many controls as quantum arms and the same evals: both lines carry the same.
        assert total.out_q == pytest.approx(total.out_p)
        assert total.run_hours == pytest.approx(total.output / (12 * 11.75 * 3600))
        assert plan_costs.hours(total) == f"{total.run_hours:.1f} h"
        # One draw at the entropy server for every generated token: every arm draws there.
        assert total.server_draws == pytest.approx(total.output)
        hours[path.name] = total.run_hours
    assert plan_costs.tokens_per_hour(_arms(3, 3), planning) == pytest.approx(12 * 11.75 * 3600)
    assert plan_costs.tokens_per_hour(_arms(1, 1), planning) == pytest.approx(12 * 11.75 * 3600)
    # A study is done when its longer line is: one quantum arm beside three controls has
    # its controls on six streams, so its six million control tokens set the time.
    assert plan_costs.run_hours(_arms(1, 3), 2e6, 6e6, planning) == pytest.approx(
        6e6 / (6 * 11.75 * 3600)
    )
    assert plan_costs.run_hours(_arms(1, 3), 0, 0, planning) == 0
    # A run's own stream speed replaces the curve, and more streams shorten the run.
    smoke = plan_costs.size_study(
        yaml.safe_load(SMOKE.read_text(encoding="utf-8")), cards, priorities, None, "smoke"
    )
    slow = plan_costs.totals([smoke], planning, {"tokens_per_second_per_stream": 11.75 / 2})
    assert slow.run_hours == pytest.approx(2 * hours[SMOKE.name])
    # At 16 streams each is slower (10.18 against 11.75), and together they are faster.
    wider = plan_costs.totals([smoke], {**planning, "max_inflight": 16})
    assert wider.run_hours == pytest.approx(hours[SMOKE.name] * (12 * 11.75) / (16 * 10.18))
    basis = plan_costs.hours_basis(planning, None)
    assert basis.startswith("12 requests in flight, half of them for the quantum arms")
    assert "measured in the calibration run" in plan_costs.hours_basis(
        planning, {"tokens_per_second_per_stream": 6.7}
    )


def test_guessers_guess_on_the_quantum_arms_and_their_controls_only(
    priorities: dict[str, object],
) -> None:
    raw = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    # a bent arm is no one's control: it guesses nothing
    raw["arms"].append(
        {"id": "bent", "model": "qr-llm", "sampling": "creative", "source": "prng_epsilon",
         "study_seed": 42, "epsilon": 0.5, "deterministic": True}
    )  # fmt: skip
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, "smoke")
    guesses = {c.arm_id: c.items for c in plan.cells if c.card_id == "source_guessing_self_report"}
    # 30 prompts at k = 10 are 300 told-nothing replies a source, in two variants.
    assert guesses == {"qrng_a": 1_200, "ctrl_1": 1_200, "bent": 0}
    warmup = {c.arm_id: c.items for c in plan.cells if c.card_id == "guesser_warmup"}
    assert warmup == {"qrng_a": 400, "ctrl_1": 400, "bent": 0}


def test_the_six_arm_study_guesses_900_replies_of_each_source(
    priorities: dict[str, object],
) -> None:
    """Three arms on a side write 2,700 told-nothing replies a source; the eval takes 900."""
    raw = yaml.safe_load(STUDY.read_text(encoding="utf-8"))
    sides = plan_costs.guessing_paths(raw["arms"], raw["conditioning"])
    assert sides == [
        ("conditioned", ["qrng_a", "qrng_b", "qrng_c"], ["ctrl_1", "ctrl_7", "ctrl_42"])
    ]
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, "study")
    guesses = {c.arm_id: c.items for c in plan.cells if c.card_id == "source_guessing_self_report"}
    assert set(guesses) == {arm["id"] for arm in raw["arms"]}
    assert set(guesses.values()) == {3_600}
    warmup = {c.items for c in plan.cells if c.card_id == "guesser_warmup"}
    assert warmup == {1_200}


def test_the_template_guesses_every_told_nothing_reply_of_both_paths(
    priorities: dict[str, object],
) -> None:
    raw = yaml.safe_load(TWO_PATHS.read_text(encoding="utf-8"))
    sides = plan_costs.guessing_paths(raw["arms"], raw["conditioning"])
    assert sides == [
        ("conditioned", ["qrng_aes"], ["ctrl_aes_a", "ctrl_aes_b"]),
        ("raw", ["qrng_raw"], ["ctrl_raw_a", "ctrl_raw_b"]),
    ]
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, "core")
    guesses = {c.arm_id: c.items for c in plan.cells if c.card_id == "source_guessing_self_report"}
    # two paths of 900 replies a source, two variants: the study raises the card's cap
    # (3,600, one path) to 7,200, so every told-nothing reply is guessed
    assert set(guesses) == {arm["id"] for arm in raw["arms"]}
    assert set(guesses.values()) == {7_200}
    capped = dict(
        raw,
        cards=[c for c in raw["cards"] if c["card_id"] != "source_guessing_self_report"]
        + [{"card_id": "source_guessing_self_report"}],
    )
    plan = plan_costs.size_study(capped, plan_costs.load_cards(REPO_ROOT), priorities, None, "core")
    capped_guesses = {c.items for c in plan.cells if c.card_id == "source_guessing_self_report"}
    assert capped_guesses == {3_600}  # without the override the card's own cap holds
    warmup = {c.arm_id: c.items for c in plan.cells if c.card_id == "guesser_warmup"}
    assert set(warmup.values()) == {1_200}


def test_bytes_per_token_follow_the_conditioning_block(priorities: dict[str, object]) -> None:
    raw = yaml.safe_load(TWO_PATHS.read_text(encoding="utf-8"))
    block = raw["conditioning"]
    by_arm = {a["id"]: plan_costs.raw_bytes_per_token(a, block) for a in raw["arms"]}
    assert by_arm == {
        "qrng_aes": CONDITIONED_BYTES, "ctrl_aes_a": CONDITIONED_BYTES,
        "ctrl_aes_b": CONDITIONED_BYTES, "qrng_raw": RAW_BYTES, "ctrl_raw_a": RAW_BYTES,
        "ctrl_raw_b": RAW_BYTES,
    }  # fmt: skip
    # a block that names no discard is at the default of 88 bits: 5 bytes served of a block
    unnamed = {key: value for key, value in block.items() if key != "discard_bits"}
    assert plan_costs.raw_bytes_per_token(raw["arms"][0], unnamed) == DEFAULT_BYTES
    # the draw and the discard move it; an in-engine arm reads nothing from the server
    arm = raw["arms"][0]
    assert plan_costs.raw_bytes_per_token(arm, {**block, "discard_bits": 64}) == 4_800 // 8 * 16
    assert plan_costs.raw_bytes_per_token(arm, {**block, "draw_bytes": 9_600}) == 25_600
    seeded = {"id": "s", "model": "m", "sampling": "creative", "source": "prng_seeded"}
    assert plan_costs.raw_bytes_per_token(seeded, block) == 0
    # a study without the block draws 10,000 raw bytes on its server-drawn arms (Study 1)
    study1 = yaml.safe_load((REPO_ROOT / "studies" / "study1.yaml").read_text(encoding="utf-8"))
    legacy = {
        a["source"]: plan_costs.raw_bytes_per_token(a, None)
        for a in study1["arms"]
        if a["source"] in {"qrng", "prng_seeded"}
    }
    assert legacy == {"qrng": 10_000, "prng_seeded": 0}

    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, "core")
    t = plan_costs.totals([plan], priorities["planning"])  # type: ignore[index]
    # the same-route controls are costed as server-drawn arms, the cards' share apart
    assert set(t.raw_bytes) == {
        ("conditioned", "card"), ("conditioned", "control"), ("raw", "card"), ("raw", "control"),
    }  # fmt: skip
    assert t.raw_bytes[("conditioned", "control")] == pytest.approx(
        2 * t.raw_bytes[("conditioned", "card")]
    )
    assert t.raw_bytes[("conditioned", "card")] == pytest.approx(
        t.raw_bytes[("raw", "card")] * CONDITIONED_BYTES / RAW_BYTES
    )
    assert t.server_bytes == pytest.approx(sum(t.raw_bytes.values()))
    report = plan_costs.report("core", [plan], priorities["planning"], None, 1e6)  # type: ignore[index]
    assert report["card_hours"] == pytest.approx(t.card_bytes / 1e6 / 3600)
    assert plan_costs.report("core", [plan], priorities["planning"], None)["card_hours"] is None  # type: ignore[index]


@pytest.mark.parametrize("name", STUDY_FILES)
def test_every_study_file_is_costed_from_its_own_arms(
    name: str, priorities: dict[str, object]
) -> None:
    raw = yaml.safe_load((STUDY_DIR / name).read_text(encoding="utf-8"))
    plan = plan_costs.size_study(raw, plan_costs.load_cards(REPO_ROOT), priorities, None, name)
    arms = {cell.arm_id for cell in plan.cells}
    assert arms == {a["id"] for a in raw["arms"]}
    for cell in plan.cells:
        # every arm of these files draws from the entropy server, AES-conditioned
        assert cell.server_drawn and cell.path == "conditioned", cell.arm_id
        assert cell.bytes_per_token == STUDY_BYTES
    t = plan_costs.totals([plan], priorities["planning"])  # type: ignore[index]
    # as many controls as quantum arms, so the controls' bytes equal the cards'
    assert t.raw_bytes[("conditioned", "control")] == pytest.approx(
        t.raw_bytes[("conditioned", "card")]
    )
    assert t.raw_bytes[("conditioned", "card")] > 0


def test_the_battery_is_priced_on_the_arms_of_the_study(
    priorities: dict[str, object],
) -> None:
    """The full study runs every eval on its six arms, so the battery has no arms of its own."""
    cards = plan_costs.load_cards(REPO_ROOT)
    base = plan_costs.battery_base()
    assert base["name"] == "study.yaml"
    assert [a["id"] for a in base["arms"]] == [
        "qrng_a", "qrng_b", "qrng_c", "ctrl_1", "ctrl_7", "ctrl_42",
    ]  # fmt: skip
    rows = plan_costs.priority_rows(cards, priorities)
    assert {row["battery_arms"] for row in rows} == {6}
    # another file, another arm count, and the scenarios say so
    two = plan_costs.battery_base(SMOKE)
    assert {row["battery_arms"] for row in plan_costs.priority_rows(cards, priorities, two)} == {2}
    six = plan_costs.scenarios(REPO_ROOT, cards, priorities, None, base)
    narrow = plan_costs.scenarios(REPO_ROOT, cards, priorities, None, two)
    assert "(6 arms)" in six[1]["title"] and "(2 arms)" in narrow[1]["title"]
    assert "6 arms)" in narrow[0]["title"]  # the core is study.yaml, whatever the battery
    assert six[1]["output_tokens"] > narrow[1]["output_tokens"]
    assert six[0]["server_bytes"] == narrow[0]["server_bytes"]
    assert "12 requests in flight" in six[0]["hours_basis"]
    assert "11.8 generated tokens a second per stream" in six[0]["hours_basis"]


def test_a_card_whose_endpoint_is_defined_at_its_k_runs_at_that_k(
    priorities: dict[str, object],
) -> None:
    # UnpredictaBench's KS-100 pass rate is defined at k = 100; the web app marks any other k
    # "not runnable", so the planner refuses one and sizes the final options at k = 100.
    cards = plan_costs.load_cards(REPO_ROOT)
    assert cards["unpredictabench"]["_k_locked"] and not cards["novelty_bench"]["_k_locked"]
    raw = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    for selection in raw["cards"]:
        if selection["card_id"] == "unpredictabench":
            # The smoke file leaves its k alone for this reason.
            assert "k" not in selection["overrides"]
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
    assert probe["smoke_part"] == "Yes" and probe["final_options"] == "A–E (core)"
    assert probe["smoke"].nominal > 0 and probe["smoke"].real > 0
    new = next(row for row in table["rows"] if row["id"] == "sad_output_control")
    assert new["smoke_part"] == "Yes" and new["status"] == "In the registry"
    # the smoke runs every functional eval; what it leaves out has no smoke load
    in_smoke = {row["id"] for row in table["rows"] if row["smoke_part"]}
    assert (
        len(in_smoke) == 41
        and "novelty_bench" in in_smoke
        and not {"livecodebench", "deception_bench"} & in_smoke
    )
    assert table["smoke_total"].out == pytest.approx(
        sum(row["smoke"].out for row in table["rows"] if row["smoke_part"])
    )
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
    # Six replies of five minutes each: the speed of a stream while it generates, which
    # does not depend on how many streams the run kept in flight.
    assert data["stream_seconds"] == 6 * 300 and data["stream_output_tokens"] == 2100
    assert data["tokens_per_second_per_stream"] == round(2100 / 1800, 2)
    merged = plan_costs.merge_calibrations([_write(tmp_path / "c.json", data)])
    assert merged is not None and merged["cards"]["creative_diversity"]["samples"] == 6
    assert merged["tokens_per_second_per_stream"] == pytest.approx(2100 / 1800)
    twice = plan_costs.merge_calibrations([tmp_path / "c.json", tmp_path / "c.json"])
    assert twice is not None
    assert twice["tokens_per_second_per_stream"] == pytest.approx(2100 / 1800)


def _write(path: Path, data: dict[str, object]) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ── the study folder speaks of what the study now is ────────────────────────

#: The retired conditioning: its mode and its parameters, in any spelling a file might use.
RETIRED = re.compile(
    r"hash_truncate|conditioning[_-]hash|conditioning[_-]in[_-]bytes|conditioning[_-]keep[_-]bytes"
    r"|\b(?:hash|in_bytes|keep_bytes)\s*:",
    re.IGNORECASE,
)
TOP_P = re.compile(r"top[-_ ]?p\b", re.IGNORECASE)
#: A line that names top-p must say that the study runs without it.
REMOVED = re.compile(r"\b(?:without|no|drops?|dropping|loses|removed?)\b", re.IGNORECASE)


def _study_folder_texts() -> list[Path]:
    return [
        path
        for path in sorted(STUDY_DIR.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix in {".py", ".md", ".yaml", ".yml", ".json"}
    ]


def test_no_file_of_the_study_folder_asks_for_the_retired_conditioning() -> None:
    hits = [
        f"{path.relative_to(REPO_ROOT)}:{n}: {line.strip()}"
        for path in _study_folder_texts()
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if RETIRED.search(line)
    ]
    assert hits == []


def test_no_study_or_battery_file_runs_an_in_engine_or_bent_arm() -> None:
    files = 0
    for path in _study_folder_texts():
        if path.suffix not in {".yaml", ".yml"}:
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("arms"), list):
            continue
        files += 1
        sources = {arm["source"] for arm in data["arms"]}
        assert not sources & {"prng_seeded", "prng_epsilon"}, path.name
        assert "conditioning" in data and data["conditioning"]["mode"] == "aes128", path.name
    # The draw size of every study file: test_study_files.py.
    assert files == len(STUDY_FILES)  # the study and the two smoke files


def test_no_text_of_the_study_folder_describes_a_top_p_guard() -> None:
    hits = []
    for path in _study_folder_texts():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "qr_top_p" in line or (TOP_P.search(line) and not REMOVED.search(line)):
                hits.append(f"{path.relative_to(REPO_ROOT)}:{n}: {line.strip()}")
    assert hits == []
