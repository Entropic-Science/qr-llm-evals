"""Repo-root pytest configuration for qr-llm-evals.

Live-marker gating (pattern from qr-llm-research): registers the ``--run-live``
CLI flag and auto-skips any test marked ``@pytest.mark.live``. Without the flag
the suite is green on a developer laptop with no on-box services.
"""

from __future__ import annotations

import functools
import threading
from pathlib import Path

import pytest

import qr_llm_evals.cards as cards_package
import qr_llm_evals.cards.loader as card_loader
from qr_llm_evals.cards import EvalCard
from qr_llm_evals.client import anthropic_judge

# The registry of the repository is read once per test process: about 0.35 s a load, at some
# two hundred places. Only that directory, which no test writes, is kept; a registry a test
# writes under tmp_path is read every time. Each call gets a dict of its own (cards are frozen).
_load_cards = card_loader.load_cards
_REGISTRY = card_loader.DEFAULT_REGISTRY_DIR.resolve()


@functools.cache
def _registry() -> dict[str, EvalCard]:
    return _load_cards(_REGISTRY)


def _cached_load_cards(registry_dir: Path | None = None) -> dict[str, EvalCard]:
    if registry_dir is None or Path(registry_dir).resolve() == _REGISTRY:
        return dict(_registry())
    return _load_cards(registry_dir)


cards_package.load_cards = _cached_load_cards  # type: ignore[assignment]
card_loader.load_cards = _cached_load_cards  # type: ignore[assignment]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Run tests marked @pytest.mark.live (require live on-box services).",
    )
    group = parser.getgroup("box acceptance")
    group.addoption(
        "--live-api", default="http://127.0.0.1:8830", help="Harness origin (not engine)"
    )
    group.addoption(
        "--live-engine", default=None, help="Engine origin; defaults to configured vLLM origin"
    )
    group.addoption("--live-model", default="qr-llm", help="Exact engine served model name")
    group.addoption(
        "--live-key-file", default=None, help="Private file containing a valid raw launch key"
    )
    group.addoption(
        "--live-disabled-key-file",
        default=None,
        help="Private file containing a disabled raw launch key",
    )


@pytest.fixture(autouse=True)
def _a_run_under_test_is_not_stopped_for_this_machines_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every run's watchdog sees a roomy disk, whatever the machine that runs the tests has.

    The watchdog stops a run when the data disk has less than 10 GiB free
    (``cards/result_checks.py``, ``disk_low``). A run on the stub engine that
    lasts longer than one look would otherwise pause on a laptop or a CI
    runner that is short of space. A test of the rule passes its own
    ``disk_free``.
    """
    monkeypatch.setattr("qr_llm_evals.runner.watchdog.free_bytes", lambda path: 1 << 50)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-live"):
        return
    skip_live = pytest.mark.skip(reason="needs --run-live to execute")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


class JudgeClock:
    """Stands in for the judge client's clock: a wait takes no time and is written down."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []
        self._lock = threading.Lock()

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.waits.append(seconds)
            self.now += seconds

    def monotonic(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def judge_clock(monkeypatch: pytest.MonkeyPatch) -> JudgeClock:
    """A judge call that is tried again waits on this clock, so no test sleeps.

    The judge client waits minutes for a rate limit or a failing provider.
    Every test gets the fake clock, also one that does not ask for it.
    """
    clock = JudgeClock()
    monkeypatch.setattr(anthropic_judge, "_sleep", clock.sleep)
    monkeypatch.setattr(anthropic_judge, "_monotonic", clock.monotonic)
    return clock
