"""The gate itself: scripts/check.py and the generated checks fixture (audit M-06)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"_gate_{name}", REPO_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CHECK = _script("check")
CHECKS_FIXTURE = _script("gen_checks_fixture")


def _gate_with(monkeypatch: pytest.MonkeyPatch, *rows: object) -> None:
    monkeypatch.setattr(CHECK, "CHECKS", rows)
    monkeypatch.setattr(CHECK, "BY_NAME", {row.name: row for row in rows})  # type: ignore[attr-defined]


def test_a_skipped_row_fails_the_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    passing = CHECK.Check("passing", ((sys.executable, "-c", "pass"),))
    skipped = CHECK.Check(
        "skipped", ((sys.executable, "-c", "pass"),), skip_unless=lambda: "the tool is missing"
    )
    _gate_with(monkeypatch, passing, skipped)

    assert CHECK.main([]) == 1
    out = capsys.readouterr().out
    assert "SKIPPED: skipped" in out and "not a green gate" in out
    assert "OK:" not in out

    assert CHECK.main(["--allow-skipped"]) == 0
    out = capsys.readouterr().out
    assert "SKIPPED: skipped" in out and "OK: passing" in out

    # A row that was not selected is not a skipped row.
    assert CHECK.main(["--only", "passing"]) == 0


def test_a_failed_row_fails_the_gate_whatever_is_allowed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failing = CHECK.Check("failing", ((sys.executable, "-c", "raise SystemExit(3)"),))
    _gate_with(monkeypatch, failing)
    assert CHECK.main(["--allow-skipped"]) == 1
    assert "FAILED: failing" in capsys.readouterr().out


def test_only_the_web_row_can_be_skipped() -> None:
    """Every other row's tool is part of the repository or of the dev install."""
    can_skip = {
        row.name
        for row in CHECK.CHECKS
        if row.skip_unless.__name__ != "<lambda>"  # the default never skips
    }
    assert can_skip == {"web"}


def test_the_gate_checks_every_generated_fixture() -> None:
    commands = {" ".join(cmd[1:]) for cmd in CHECK.BY_NAME["schemas"].commands}
    assert commands == {
        "scripts/export_schemas.py --check",
        "scripts/gen_design_fixtures.py --check",
        "scripts/gen_checks_fixture.py --check",
    }
    # The registry document is the other generated file with a row of its own (invariant 7).
    assert [" ".join(cmd[1:]) for cmd in CHECK.BY_NAME["evals-doc"].commands] == [
        "scripts/gen_evals_doc.py --check"
    ]


def test_the_checks_fixture_is_up_to_date_and_a_stale_one_is_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert CHECKS_FIXTURE.main(["--check"]) == 0, capsys.readouterr().out

    committed = REPO_ROOT / "apps/web/src/components/run/checks-fixture.json"
    stale = tmp_path / "checks-fixture.json"
    stale.write_text(
        committed.read_text(encoding="utf-8").replace(
            '"checks_version"', '"checks_version_was"', 1
        ),
        encoding="utf-8",
    )
    before = stale.read_bytes()
    assert CHECKS_FIXTURE.main(["--check", str(stale)]) == 1
    assert "out of date" in capsys.readouterr().out
    assert stale.read_bytes() == before, "--check writes nothing"

    # A file that is missing is out of date too, and written without --check.
    fresh = tmp_path / "fresh.json"
    assert CHECKS_FIXTURE.main(["--check", str(fresh)]) == 1
    assert CHECKS_FIXTURE.main([str(fresh)]) == 0
    assert fresh.read_bytes() == committed.read_bytes().replace(b"\r\n", b"\n")
