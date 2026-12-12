"""scripts/audit_endpoints.py and scripts/gen_registry_canary.py: the tools of the acceptance run."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.endpoint_meta import meta_for
from qr_llm_evals.cards.estimates import tokens_per_arm
from qr_llm_evals.models.schema import StudyConfig

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _script("audit_endpoints")
CANARY = _script("gen_registry_canary")


def _table(tables: Path, card: str, outcome: str, **content: Any) -> None:
    path = tables / f"{card}--{outcome}.json"
    path.write_text(json.dumps({"card_id": card, "endpoint": outcome, **content}), "utf-8")


def test_the_audit_reads_every_outcome_of_the_register() -> None:
    register = AUDIT.register_outcomes(AUDIT.REGISTER.read_text(encoding="utf-8"))
    cards = load_cards()
    assert {card_id for card_id, _ in register} == set(cards)
    statuses = {status for status, _ in register.values()}
    assert statuses >= AUDIT.AVAILABLE and AUDIT.SPECIAL in statuses


def test_the_audit_names_a_missing_value_and_a_value_the_register_does_not_know(
    tmp_path: Path,
) -> None:
    register = {
        ("a", "scored"): ("per reply", "available"),
        ("a", "grouped"): ("per group", "available"),
        ("a", "empty"): ("judged", "available"),
        ("a", "block"): ("special block", "available: in a designed study"),
        ("a", "absent"): ("not implemented", "E: write it"),
        ("a", "surprise"): ("code not called", "D: call it"),
        ("a", "renamed"): ("other name", "available: read from the stored `x`"),
        ("a", "renamed_empty"): ("other name", "available: read from the stored `y`"),
        ("a", "in_another_table"): ("other name", "available as rows of `scored`; no table"),
        ("a", "a_letter"): ("other name", "no package: a letter is a category"),
        ("b", "elsewhere"): ("per reply", "available"),
    }
    _table(tmp_path, "a", "renamed", comparisons=[{"available": True}])
    _table(tmp_path, "a", "a_letter", comparisons=[{"available": True}])
    _table(tmp_path, "a", "scored", comparisons=[{"available": True}])
    _table(tmp_path, "a", "grouped", comparisons=[], special={"kind": "per_arm"})
    _table(tmp_path, "a", "empty", comparisons=[{"available": False, "reason": "one prompt"}])
    _table(tmp_path, "a", "block", comparisons=[], special=None)
    _table(tmp_path, "a", "surprise", controls=[{"available": True}])
    lines = AUDIT.audit(["a"], tmp_path, register)
    assert lines == [
        "EXTRA    a/a_letter (other name): the table has a value",
        "NOTE     a/block (special block) has no value; register: available: in a designed study",
        "MISSING  a/empty (judged): one prompt",
        "MISSING  a/renamed_empty (other name): no table",
        "EXTRA    a/surprise (code not called): the table has a value",
    ]


def test_the_audit_runs_on_a_study_folder(tmp_path: Path, capsys: Any) -> None:
    fixture = Path(__file__).parent / "fixtures" / "bundle_mini"
    assert AUDIT.main([str(tmp_path)]) == AUDIT.EXIT_UNREADABLE
    code = AUDIT.main([str(fixture), "--tables", str(fixture / "golden" / "tables")])
    out = capsys.readouterr().out
    # The fixture was archived before the group phase, so its group outcomes have no table.
    assert code == AUDIT.EXIT_DISAGREES and "unpredictabench/wasserstein_z (per group)" in out


def test_the_canary_study_is_generated_and_takes_every_eval_at_its_smallest_size() -> None:
    assert CANARY.main(["--check"]) == 0
    study = StudyConfig.model_validate(yaml.safe_load(CANARY.TARGET.read_text(encoding="utf-8")))
    cards = load_cards()
    assert study.design is None and len(study.arms) == 3
    chosen = [selection.card_id for selection in study.cards]
    assert set(chosen) == set(cards) - set(CANARY.LEFT_OUT)
    for selection in study.cards:
        card = cards[selection.card_id]
        tokens_per_arm(card, selection.overrides)  # raises when an override leaves the bounds
        if card.k is not None and card.k_bounds is not None:
            # The lowest k of the card, or the card's own where its headline outcome needs it.
            locked = any(meta_for(card.id, e).k_locked for e in card.endpoints.primary)
            lowest = card.k if locked else card.k_bounds[0]
            assert (selection.overrides.k or card.k) == lowest, card.id
        assert (selection.overrides.items or card.dataset.items) <= max(CANARY.ITEMS, 0) or (
            card.dataset.items <= CANARY.ITEMS
        ), card.id
        # An eval that reads another eval's replies comes after it.
        source = card.dataset.source.removeprefix("derived:")
        if card.dataset.source.startswith("derived:") and source in cards:
            assert chosen.index(source) < chosen.index(card.id), card.id
