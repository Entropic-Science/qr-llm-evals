#!/usr/bin/env python
"""A local backend on the stub engine, for the scripted rehearsal of the web app.

The app is the production one (``create_app``) with the real eval registry; only the
engine, the judge and the summary model are stand-ins, as in ``scripts/smoke.py``. Two
api.entropic.science keys are registered (``ADMIN_KEY`` and ``USER_KEY``), so the web
app's sign-up works without the network. One route is added for the rehearsal alone:

    POST /rehearsal/engine {"fail": true|false}

``fail: true`` makes every later reply of the stub engine answer 500, so the stop rule of
generation errors fires and pauses the run; ``false`` heals it. Nothing else differs from
the server on the box.

    python scripts/rehearsal/server.py <work dir> <assets dir> <port> [<web origin>]

The work dir gets ``data/``, ``token-log/`` and ``api-keys.json``. It is meant to be new and
empty for each rehearsal (``rehearse.py`` makes one under the system's temporary folder).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import Request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "tests"))

from qr_llm_evals.api import create_app  # noqa: E402
from qr_llm_evals.api.app import default_orchestrator_factory  # noqa: E402
from qr_llm_evals.api.ratelimit import TokenBucketLimiter  # noqa: E402
from qr_llm_evals.cards import load_cards  # noqa: E402
from qr_llm_evals.config import load_settings  # noqa: E402
from qr_llm_evals.store import Store  # noqa: E402
from stub_engine import Reply, StubEngine, StubJudge  # noqa: E402

#: Synthetic keys of the two accounts the rehearsal signs up; they open nothing anywhere else.
ADMIN_KEY = "qrk_rehearsal_admin_0123456789abcdef"
USER_KEY = "qrk_rehearsal_user_0123456789abcdef"


def _keys_file(work: Path) -> Path:
    path = work / "api-keys.json"
    rows = [
        {"name": name, "key_sha256": hashlib.sha256(key.encode()).hexdigest()}
        for name, key in (("rehearsal-admin", ADMIN_KEY), ("rehearsal-user", USER_KEY))
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def main(argv: list[str]) -> None:
    work, assets, port = Path(argv[0]).resolve(), Path(argv[1]).resolve(), int(argv[2])
    web = argv[3] if len(argv) > 3 else "http://127.0.0.1:5173"
    work.mkdir(parents=True, exist_ok=True)
    settings = load_settings(
        {
            "QR_EVALS_DATA_DIR": str(work / "data"),
            "QR_EVALS_KEYS_FILE": str(_keys_file(work)),
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            # As on the box: twelve streams, six of them quantum.
            "QR_EVALS_MAX_INFLIGHT": "12",
            "QR_EVALS_TOKEN_LOG_DIR": str(work / "token-log"),
            "QR_EVALS_ASSETS_DIR": str(assets),
            "QR_EVALS_CORS_ORIGINS": web,
        }
    )
    failing = {"on": False}

    def script(body: dict[str, Any]) -> Reply | None:
        return Reply(status=500) if failing["on"] else None

    cards = load_cards()
    engine = StubEngine(token_log_dir=work / "token-log", script=script)
    store = Store(settings.data_dir)

    def narrative(request: httpx.Request) -> httpx.Response:
        text = "Synthetic data of the stub engine; no scientific conclusion."
        choice = {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    app = create_app(
        settings,
        store=store,
        cards=cards,
        repo_root=ROOT,
        orchestrator_factory=default_orchestrator_factory(
            settings,
            store,
            cards,
            repo_root=ROOT,
            transport=engine.transport,
            judge_transport=StubJudge().transport,
        ),
        engine_transport=engine.transport,
        readiness_transport=engine.transport,
        analysis_transport=httpx.MockTransport(narrative),
        judge_transport=StubJudge().transport,
        limiter=TokenBucketLimiter(rate_per_s=1000, burst=1000),
    )

    @app.post("/rehearsal/engine")
    async def engine_knob(request: Request) -> dict[str, bool]:
        failing["on"] = bool((await request.json()).get("fail"))
        return {"fail": failing["on"]}

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main(sys.argv[1:])
