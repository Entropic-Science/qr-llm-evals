"""Repo-root pytest configuration for qr-llm-evals.

Live-marker gating (pattern from qr-llm-research): registers the ``--run-live``
CLI flag and auto-skips any test marked ``@pytest.mark.live``. Without the flag
the suite is green on a developer laptop with no on-box services.
"""

from __future__ import annotations

import pytest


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
