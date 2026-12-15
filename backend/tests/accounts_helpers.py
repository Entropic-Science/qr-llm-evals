"""Helpers shared by test files (moved out of test_accounts.py; a test file imports no other test file)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from api_helpers import API, FIXTURES
from qr_llm_evals.accounts import (
    Accounts,
)
from qr_llm_evals.api import create_app
from qr_llm_evals.api.ratelimit import TokenBucketLimiter
from qr_llm_evals.cards import load_cards
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.verify import FileKeyVerifier, sha256_hex
from readiness_helpers import StubReadiness

KEY_A = "qrk_" + "alice_key_0123456789abcdef"


KEY_B = "qrk_" + "bob_key_0123456789abcdefgh"


PASSWORD = "correct horse battery"


FAST_N = 2**4  # scrypt cost for tests; the default takes ~50 ms per hash


def _write_keys(path: Path, *, a_disabled: bool = False, with_a: bool = True) -> None:
    rows: list[dict[str, Any]] = [{"name": "bob", "key_sha256": sha256_hex(KEY_B)}]
    if with_a:
        row: dict[str, Any] = {"name": "alice", "key_sha256": sha256_hex(KEY_A)}
        if a_disabled:
            row["disabled"] = True
        rows.append(row)
    path.write_text(json.dumps(rows), encoding="utf-8")


def _settings(tmp_path: Path, **extra: str) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    keys_file = tmp_path / "api-keys.json"
    _write_keys(keys_file)
    return load_settings(
        {
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(keys_file),
            "QR_EVALS_MAX_ACTIVE_RUNS_PER_KEY": "1",
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            **extra,
        }
    )


def _app(settings: Settings, *, limiter: TokenBucketLimiter | None = None) -> FastAPI:
    return create_app(
        settings,
        verifier=FileKeyVerifier(settings.keys_file),
        accounts=Accounts(Path(settings.data_dir) / "accounts.sqlite", scrypt_n=FAST_N),
        cards=load_cards(FIXTURES / "evals"),
        limiter=limiter
        if limiter is not None
        else TokenBucketLimiter(rate_per_s=1000.0, burst=1000),
        repo_root=FIXTURES,
        # No engine behind this app: the tests are about who may launch.
        readiness_checker=StubReadiness(),
    )


async def _signup(
    client: httpx.AsyncClient, username: str = "alice", key: str = KEY_A
) -> dict[str, Any]:
    resp = await client.post(
        f"{API}/auth/signup", json={"username": username, "password": PASSWORD, "api_key": key}
    )
    assert resp.status_code == 201, resp.text
    data: dict[str, Any] = resp.json()
    return data


def _error(resp: httpx.Response, status: int) -> dict[str, Any]:
    assert resp.status_code == status, resp.text
    err: dict[str, Any] = resp.json()["error"]
    return err
