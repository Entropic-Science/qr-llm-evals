"""Repo-root pytest configuration for qr-llm-evals.

Live-marker gating (pattern from qr-llm-research): registers the ``--run-live``
CLI flag and auto-skips any test marked ``@pytest.mark.live``. Without the flag
the suite is green on a developer laptop with no on-box services.
"""

from __future__ import annotations

import threading

import pytest

from qr_llm_evals.client import anthropic_judge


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
