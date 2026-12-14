"""A complete run of the archived mini bundle behind an app, for the tests of a run's results.

Moved out of test_api_studies.py so that no test file imports another.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from qr_llm_evals.accounts import Accounts
from qr_llm_evals.api import create_app
from qr_llm_evals.api.deps import sha256_hex
from qr_llm_evals.cards import load_cards
from qr_llm_evals.config import load_settings
from qr_llm_evals.keys.verify import FileKeyVerifier
from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.store import Run, Store

FIXTURE = Path(__file__).parent / "fixtures" / "bundle_mini"
REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_TOKEN = "host_test_token"


def _narrative(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    assert body["model"] == "qr-llm"
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "No numeric claims."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        },
    )


#: The repository of the fake decision module (``fixtures/registry/studies/fake_decision``).
MODULE_ROOT = Path(__file__).parent / "fixtures" / "registry"


def results_app(
    tmp_path: Path, state: str = "complete", decision: dict[str, object] | None = None
) -> tuple[Store, Run, object]:
    settings = load_settings(
        {
            "QR_EVALS_ALLOW_KEY_LAUNCH": "1",
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(tmp_path / "keys.json"),
            "QR_EVALS_VLLM_ORIGIN": "http://narrative",
        }
    )
    # The owner's linked key is looked up by its digest when the run is analysed.
    Path(settings.keys_file).write_text(
        json.dumps([{"name": "owner", "key_sha256": "a" * 64}]), encoding="utf-8"
    )
    config = yaml.safe_load((REPO_ROOT / "studies" / "study1.yaml").read_text(encoding="utf-8"))
    if decision is not None:
        config["decision"] = {"module": "fake_decision", "settings": decision}
    study = StudyConfig.model_validate(config)
    store = Store(settings.data_dir)
    # The analysis asks whether the run's owner may still use the engine.
    accounts = Accounts(Path(settings.data_dir) / "accounts.sqlite", scrypt_n=2**4)
    owner = accounts.create_user(
        "owner",
        "correct horse battery",
        key_sha256="a" * 64,
        key_name="owner",
        key_fingerprint="a" * 8,
    )
    study_dir = store.freeze_study(study, "# Frozen preregistration\n")
    shutil.copy2(FIXTURE / "prereg-plan.json", study_dir.path / "prereg-plan.json")
    run = Run(
        run_id="run_results",
        study_id=study_dir.study_id,
        kind="pilot",
        state=state,  # type: ignore[arg-type]
        created_at=datetime(2026, 9, 15, tzinfo=UTC),
        key_name="test-key",
        owner_id=owner.user_id,
        host_token_hash=sha256_hex(HOST_TOKEN),
        prereg_hash=study_dir.prereg_sha256.read_text(encoding="utf-8").split()[0],
        config_hash=config_hash(study),
        tier0_source="engine_log",
    )
    run_store = store.create_run(run)
    shutil.copytree(FIXTURE / "runs" / "run_mini" / "arms", run_store.run_dir.arms_dir)
    app = create_app(
        settings,
        store=store,
        verifier=FileKeyVerifier(settings.keys_file),
        accounts=accounts,
        cards=load_cards(),
        analysis_transport=httpx.MockTransport(_narrative),
        repo_root=MODULE_ROOT if decision is not None else None,
    )
    return store, run, app


#: The bound of a wait for an analysis: about 15 s alone, much more under ``-n auto``.
ANALYSIS_WAIT_S = 120


async def wait_complete(client: httpx.AsyncClient, run_id: str) -> None:
    deadline = time.monotonic() + ANALYSIS_WAIT_S
    while time.monotonic() < deadline:
        body = (await client.get(f"/api/runs/{run_id}")).json()
        if body["run"]["state"] == "complete":
            return
        await asyncio.sleep(0.02)
    raise AssertionError("analysis did not finish")
