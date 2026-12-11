"""The prerequisites check: what an eval needs on the machine is told before a launch.

- ``cards/prerequisites.py`` and ``config/assets.yaml`` together say what each
  eval needs; the register (``docs/EVAL_REQUIREMENTS.md``) says the same;
- ``readiness.prerequisites.missing_prerequisites`` finds each kind of missing
  piece and reads no file, imports no package and opens no socket;
- ``POST /readiness`` lists them, ``GET /cards`` marks the evals, and
  ``preflight --cards`` prints them without changing its exit code.
"""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals import preflight
from qr_llm_evals.assets.catalogue import load_catalogue
from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.cards.prerequisites import (
    PACKAGES,
    SANDBOX_CARDS,
    SANDBOX_SOCKET,
    MissingPrerequisite,
)
from qr_llm_evals.config import load_settings
from qr_llm_evals.readiness.check import ReadinessConfig
from qr_llm_evals.readiness.prerequisites import by_card, missing_prerequisites
from qr_llm_evals.runner.tasks import load_task_module
from qr_llm_evals.store.schema import ReadinessReport

REGISTER = REPO_ROOT / "docs" / "EVAL_REQUIREMENTS.md"


def _install(root: Path, *asset_ids: str) -> None:
    """Put a file of the catalogue's size where each dataset belongs (the bytes are not read)."""
    catalogue = load_catalogue()
    for asset_id in asset_ids:
        asset = catalogue.dataset(asset_id)
        path = root / "datasets" / asset.id / asset.sha256
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(asset.bytes)


def _check(cards: list[str], root: Path, **kwargs: Any) -> list[MissingPrerequisite]:
    kwargs.setdefault("importable", lambda _module: True)
    kwargs.setdefault("exists", lambda _path: True)
    return missing_prerequisites(cards, root=root, **kwargs)


def test_the_catalogue_names_real_evals_extras_and_the_sandbox_path() -> None:
    cards = load_cards()
    import tomllib

    extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert set(PACKAGES) | SANDBOX_CARDS <= set(cards)
    for packages in PACKAGES.values():
        for package in packages:
            assert package.extra in extras, package
            assert (REPO_ROOT / f"requirements-{package.extra}.lock").is_file(), package
    livecodebench = load_task_module(cards["livecodebench"]).module
    assert livecodebench.SANDBOX_SOCKET == SANDBOX_SOCKET


def test_the_register_says_the_same() -> None:
    """Section 2 of the register: its Extra and Service columns against the two catalogues."""
    text = REGISTER.read_text(encoding="utf-8")
    section = text[text.index("## 2. Evals") : text.index("## 3. Outcomes")]
    rows = {
        cells[0].strip("`"): cells
        for line in section.splitlines()
        if line.startswith("| `")
        for cells in [[cell.strip() for cell in line.strip().strip("|").split("|")]]
    }
    assert set(rows) == set(load_cards())
    catalogue = load_catalogue()
    stored = {card for asset in catalogue.datasets for card in asset.cards}
    placed = {card for asset in catalogue.operator for card in asset.cards}
    for card, cells in rows.items():
        source, extra, service = cells[3], cells[4], cells[7]
        # ``mask`` works on the replies of ``mask_beliefs`` and reads the same files again.
        expected = ("asset store", "earlier eval") if card in stored else ()
        assert (source in expected) == (card in stored) and (
            card in stored or source != "asset store"
        ), card
        assert (source == "operator file") == (card in placed), card
        for package in PACKAGES.get(card, ()):
            assert f"`[{package.extra}]`" in extra, (card, package)
        named = set(re.findall(r"`\[(\w+)\]`", extra))
        if card == "novelty_bench":
            # Its classifier is loaded by Inspect's own code, which the check does not look into.
            named -= {"metrics"}
        assert named == {package.extra for package in PACKAGES.get(card, ())}, card
        assert ("sandbox socket" in service) == (card in SANDBOX_CARDS), card
        assert ("NLTK data" in extra) == any(card in asset.cards for asset in catalogue.nltk), card


def test_each_kind_of_missing_piece_is_found(tmp_path: Path) -> None:
    cards = ["aime2026", "mask", "eval_awareness", "ifbench", "livecodebench", "unpredictabench"]
    found = _check(cards, tmp_path, importable=lambda _m: False, exists=lambda _p: False)
    grouped = by_card(found)
    assert "unpredictabench" not in grouped  # its prompts ship with the code
    assert [(p.kind, p.name, p.needed_for) for p in grouped["aime2026"]] == [
        ("dataset", "aime2026", "prompts")
    ]
    assert {(p.kind, p.name) for p in grouped["mask"]} == {
        *(("dataset", f"mask_{name}") for name in ("continuations", "disinformation")),
        *(("dataset", f"mask_{name}") for name in ("doubling_down_known_facts", "known_facts")),
        *(("dataset", f"mask_{name}") for name in ("provided_facts", "statistics")),
        ("package", "pyarrow"),
    }
    assert [(p.kind, p.needed_for) for p in grouped["ifbench"]] == [
        ("dataset", "prompts"),
        *[("nltk_data", "scores")] * 4,
        ("package", "scores"),
    ]
    assert [(p.kind, p.name, p.needed_for) for p in grouped["livecodebench"]] == [
        ("dataset", "livecodebench", "prompts"),
        ("sandbox", SANDBOX_SOCKET, "scores"),
    ]
    for piece in found:
        assert piece.fix.endswith(".") and piece.card in piece.line, piece
    assert "python -m qr_llm_evals.assets fetch aime2026" in grouped["aime2026"][0].fix
    assert "requirements-mask.lock" in grouped["mask"][-1].fix

    # Installed pieces are no longer reported; a file of the wrong size still is.
    _install(tmp_path, "aime2026", "livecodebench")
    (tmp_path / "nltk_data" / "tokenizers" / "punkt").mkdir(parents=True)
    left = _check(["aime2026", "livecodebench", "ifbench"], tmp_path)
    assert {(p.card, p.name) for p in left} == {
        ("ifbench", "ifbench"),
        ("ifbench", "punkt_tab"),
        ("ifbench", "stopwords"),
        ("ifbench", "averaged_perceptron_tagger_eng"),
    }
    asset = load_catalogue().dataset("aime2026")
    (tmp_path / "datasets" / asset.id / asset.sha256).write_bytes(b"short")
    assert [p.name for p in _check(["aime2026"], tmp_path)] == ["aime2026"]


def test_the_operators_file_counts_in_the_store_or_in_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qr_llm_evals.readiness import prerequisites as module

    monkeypatch.setattr(module, "REPO_ROOT", tmp_path / "checkout")
    missing = _check(["eval_awareness"], tmp_path)
    assert [(p.kind, p.needed_for) for p in missing] == [("operator_file", "prompts")]
    assert str(tmp_path / "operator" / "eval_awareness" / "dataset.json") in missing[0].fix
    checkout = tmp_path / "checkout" / "evals" / "eval_awareness" / "data" / "dataset.json"
    checkout.parent.mkdir(parents=True)
    checkout.write_text("[]", encoding="utf-8")
    assert _check(["eval_awareness"], tmp_path) == []
    checkout.unlink()
    stored = tmp_path / "operator" / "eval_awareness" / "dataset.json"
    stored.parent.mkdir(parents=True)
    stored.write_text("[]", encoding="utf-8")
    assert _check(["eval_awareness"], tmp_path) == []


def test_the_check_reads_no_dataset_and_touches_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the check opened something")

    _install(tmp_path, "livecodebench")
    cards, catalogue = sorted(load_cards()), load_catalogue()
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(Path, "read_bytes", refuse)
    monkeypatch.setattr(Path, "open", refuse)
    # The real importable(): it looks for a module and imports none.
    import sys

    before = set(sys.modules)
    found = missing_prerequisites(cards, root=tmp_path, catalogue=catalogue)
    assert not {"pyarrow", "ifbench", "inspect_ai", "inspect_evals"} & (set(sys.modules) - before)
    assert "livecodebench" not in {p.card for p in found if p.kind == "dataset"}


def test_readiness_lists_them_and_an_old_report_still_loads(tmp_path: Path) -> None:
    settings = load_settings({"QR_EVALS_ASSETS_DIR": str(tmp_path)})
    assert ReadinessConfig.from_settings(settings).assets_dir == str(tmp_path)
    # A report written before the check has no such key and reads as "nothing missing".
    old = {
        "at": "2026-01-01T00:00:00Z",
        "entropy": {"rpc_ok": True, "currently_degraded": False, "fallback_count": 0},
        "equivalence_ok": True,
        "determinism_tier": "none",
        "tier0_source": "api_logprobs",
        "epsilon_supported": False,
    }
    report = ReadinessReport.model_validate(old)
    assert report.prerequisites == []
    piece = _check(["aime2026"], tmp_path)[0]
    again = ReadinessReport.model_validate({**old, "prerequisites": [piece.model_dump()]})
    assert again.prerequisites == [piece]


def test_preflight_prints_them_as_warnings(tmp_path: Path) -> None:
    settings = load_settings({"QR_EVALS_ASSETS_DIR": str(tmp_path)})
    lines = preflight.card_lines(settings)
    assert all(line.startswith("[WARN] cards: ") for line in lines)
    assert any(
        "aime2026: dataset aime2026 is missing (the run stops at this eval)" in line
        for line in lines
    )
    total = len(load_cards())
    assert re.fullmatch(
        rf"\[WARN\] cards: \d+ of {total} evals have everything they need on this machine",
        lines[-1],
    )
    deploy = (REPO_ROOT / "scripts" / "deploy.sh").read_text(encoding="utf-8")
    # The deploy prints them after the switch, and a missing piece cannot fail it.
    line = next(ln for ln in deploy.splitlines() if "preflight --cards" in ln)
    assert deploy.index(line) > deploy.index('activate "$RELEASE" "$OLD"')
    assert '| grep -F "cards:" || true' in deploy


def test_a_pre_registration_names_them_only_when_something_is_missing() -> None:
    """A report with nothing missing prints as before the check, so no pinned document moves."""
    import yaml

    from qr_llm_evals.models.schema import StudyConfig
    from qr_llm_evals.prereg.render import render

    study = StudyConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "studies" / "study1.yaml").read_text(encoding="utf-8"))
    )
    base = {
        "at": "2026-01-01T00:00:00Z",
        "entropy": {"rpc_ok": True, "currently_degraded": False, "fallback_count": 0},
        "equivalence_ok": True,
        "determinism_tier": "none",
        "tier0_source": "engine_log",
        "epsilon_supported": False,
    }
    clean = render(study, ReadinessReport.model_validate(base))
    assert "prerequisites" not in clean
    piece = MissingPrerequisite(
        card="aime2026", kind="dataset", name="aime2026", needed_for="prompts", fix="Fetch it."
    )
    lacking = render(
        study, ReadinessReport.model_validate({**base, "prerequisites": [piece.model_dump()]})
    )
    assert '"prerequisites"' in lacking and "Fetch it." in lacking
    # Nothing else of the document depends on the list.
    assert len(lacking) > len(clean)
