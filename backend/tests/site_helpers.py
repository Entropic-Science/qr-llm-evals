"""A running app with signed-in accounts, for the tests of accounts, usage and run control.

``Site`` signs accounts up, launches the stub study and controls runs. The
settings name two launch keys (alice and bob) in a keys file.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from api_helpers import API, Harness, _at_rest, _study_dict, _wait_state
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.verify import sha256_hex
from stub_engine import StubEngine

KEY_A = "qrk_" + "alice_key_0123456789abcdef"
KEY_B = "qrk_" + "bob_key_0123456789abcdefgh"
KEY_ADMIN = "qrk_" + "admin_key_0123456789abcdef"
ANTHROPIC = "sk-ant-" + "api03-usage-secret-0123456789"
PASSWORD = "correct horse battery"


def site_settings(tmp_path: Path, **extra: str) -> Settings:
    keys_file = tmp_path / "api-keys.json"
    keys_file.write_text(
        json.dumps(
            [
                {"name": "alice", "key_sha256": sha256_hex(KEY_A)},
                {"name": "bob", "key_sha256": sha256_hex(KEY_B)},
                {"name": "admin", "key_sha256": sha256_hex(KEY_ADMIN)},
            ]
        ),
        encoding="utf-8",
    )
    return load_settings(
        {
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(keys_file),
            "QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY": "5",
            "QR_EVALS_MAX_INFLIGHT": "2",
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            # Where the stub engine writes its token logs (test_api.Harness).
            "QR_EVALS_TOKEN_LOG_DIR": str(tmp_path / "token-log"),
            "QR_EVALS_SHUTDOWN_DRAIN_S": "0",
            **extra,
        }
    )


class Site:
    """A running app, a client, and helpers for signed-in users."""

    def __init__(self, harness: Harness, client: httpx.AsyncClient) -> None:
        self.h = harness
        self.c = client

    async def signup(self, name: str = "alice", key: str = KEY_A) -> tuple[dict[str, str], str]:
        resp = await self.c.post(
            f"{API}/auth/signup", json={"username": name, "password": PASSWORD, "api_key": key}
        )
        assert resp.status_code == 201, resp.text
        data = resp.json()
        return {"Authorization": f"Bearer {data['session_token']}"}, data["user"]["user_id"]

    async def launch(self, auth: dict[str, str], **body: Any) -> httpx.Response:
        payload = {
            "config": _study_dict(),
            "kind": "pilot",
            "provider_keys": {"anthropic": ANTHROPIC},
            **body,
        }
        return await self.c.post(f"{API}/runs", json=payload, headers=auth)

    async def control(
        self, launched: dict[str, Any], action: str, auth: dict[str, str] | None = None
    ) -> httpx.Response:
        """A control request with ``auth`` as its proof, else with the run's host token."""
        return await self.c.post(
            f"{API}/runs/{launched['run_id']}/control",
            json={"action": action},
            headers=auth if auth is not None else {"X-Host-Token": launched["host_token"]},
        )

    async def run_to(self, launched: dict[str, Any], states: set[str]) -> dict[str, Any]:
        started = await self.control(launched, "start")
        assert started.status_code == 200, started.text
        return await _wait_state(self.c, launched["run_id"], states)

    async def at_rest(self, run_id: str, timeout: float = 15.0) -> None:
        """Wait until no reply of the run is in flight. A run is ``paused`` before the
        replies under way have ended, and a resume is refused until they have."""
        await _at_rest(self.h.state, run_id, timeout)

    async def held(self, n: int = 1) -> list[str]:
        """Wait until ``n`` replies of a holding engine are in flight (``StubEngine(hold=True)``)."""
        return await asyncio.to_thread(self.h.engine.wait_held, n)

    async def usage(self, auth: dict[str, str]) -> dict[str, Any]:
        resp = await self.c.get(f"{API}/me/usage", headers=auth)
        assert resp.status_code == 200, resp.text
        data: dict[str, Any] = resp.json()
        return data


@asynccontextmanager
async def open_site(settings: Settings, engine: StubEngine | None = None) -> AsyncIterator[Site]:
    h = Harness(settings, engine=engine)
    async with (
        h.app.router.lifespan_context(h.app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app), base_url="http://test") as c,
    ):
        try:
            yield Site(h, c)
        finally:
            # A reply still held would keep the shutdown waiting for it.
            h.engine.stop_holding()


__all__ = [
    "ANTHROPIC",
    "KEY_A",
    "KEY_ADMIN",
    "KEY_B",
    "PASSWORD",
    "Site",
    "open_site",
    "site_settings",
]
