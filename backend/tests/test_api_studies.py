"""S25: background analysis, public artifacts, safe bundles, and withdrawal."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import yaml
import zstandard

from qr_llm_evals.accounts import Accounts
from qr_llm_evals.api import create_app
from qr_llm_evals.api.deps import sha256_hex
from qr_llm_evals.cards import load_cards
from qr_llm_evals.config import load_settings
from qr_llm_evals.keys.verify import FileKeyVerifier
from qr_llm_evals.models.schema import RETIREMENT_MESSAGE, StudyConfig, config_hash
from qr_llm_evals.runner.control import RunControlError
from qr_llm_evals.store import Run, Store
from qr_llm_evals.store.bundle import (
    RETIRED_CONDITIONING_NOTE,
    UnreadableStudyError,
    load_frozen_study,
)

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


def _setup(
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


async def _wait_complete(client: httpx.AsyncClient, run_id: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        body = (await client.get(f"/api/runs/{run_id}")).json()
        if body["run"]["state"] == "complete":
            return
        await asyncio.sleep(0.02)
    raise AssertionError("analysis did not finish")


async def test_a_paused_run_gets_a_partial_analysis_and_keeps_its_state(tmp_path: Path) -> None:
    """``POST /runs/{id}/analyse`` took a complete run only. A paused run is now analysed as
    partial: its own id, its state untouched, every file labelled, no model asked for prose."""
    store, run, app = _setup(tmp_path, state="paused")
    host = {"X-Host-Token": HOST_TOKEN}
    async with app.router.lifespan_context(app):
        live = app.state.qr.live_run(run.run_id)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            started = await client.post(f"/api/runs/{run.run_id}/analyse", headers=host)
            assert started.status_code == 202, started.text
            body = started.json()
            assert body["partial"] is True and body["state"] == "paused"
            analysis_id = body["analysis_id"]
            assert analysis_id.startswith("p_")

            base = f"/api/studies/{run.study_id}/analysis/{analysis_id}"
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and live.partial_analysis_running:
                await asyncio.sleep(0.02)
            assert not live.partial_analysis_running
            index = await client.get(f"{base}/index", params={"run_id": run.run_id})
            assert index.status_code == 200, index.text
            # The run was never taken out of its state, so a crash could not leave it in another.
            assert (await client.get(f"/api/runs/{run.run_id}")).json()["run"]["state"] == "paused"

            manifest = index.json()["manifest"]
            assert manifest["partial"]["run_state"] == "paused"
            assert "Not a result of the study" in manifest["partial"]["note"]
            assert "narrative" not in manifest  # no model wrote about it
            table_name = index.json()["tables"][0]
            table = await client.get(f"{base}/tables/{table_name}")
            assert table.json()["partial"]["run_state"] == "paused"
            # Computed again when the run has more replies, under the same name: never cached for good.
            assert "immutable" not in table.headers["cache-control"]
            narrative = await client.get(f"{base}/narrative.md")
            assert narrative.text.startswith("# No narrative: this is a partial analysis")
            study = (await client.get(f"/api/studies/{run.study_id}")).json()
            assert study["analyses"][run.run_id] == [analysis_id]

            # While one is computed, a second is refused and the run cannot be resumed under it.
            assert live.begin_partial_analysis()
            try:
                again = await client.post(f"/api/runs/{run.run_id}/analyse", headers=host)
                assert again.status_code == 409 and "already running" in again.text
                with pytest.raises(RunControlError, match="a partial analysis of this run is"):
                    live.resume(app.state.qr.orchestrator_factory)
            finally:
                live.end_partial_analysis()
    del store


async def test_a_run_that_is_going_or_never_started_is_not_analysed(tmp_path: Path) -> None:
    _, run, app = _setup(tmp_path, state="paused")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        live = app.state.qr.live_run(run.run_id)
        for state in ("created", "ready", "running"):
            live.set_state(state)
            refused = await client.post(
                f"/api/runs/{run.run_id}/analyse", headers={"X-Host-Token": HOST_TOKEN}
            )
            assert refused.status_code == 409, state
            assert f"for a partial analysis (currently {state})" in refused.text
            assert not live.partial_analysis_running


async def test_analysis_results_bundle_and_withdrawal(tmp_path: Path) -> None:
    store, run, app = _setup(tmp_path)
    async with app.router.lifespan_context(app):
        live = app.state.qr.live_run(run.run_id)
        progress = live.bus.subscribe()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            started = await client.post(
                f"/api/runs/{run.run_id}/analyse",
                headers={"X-Host-Token": HOST_TOKEN},
            )
            assert started.status_code == 202, started.text
            analysis_id = started.json()["analysis_id"]
            await _wait_complete(client, run.run_id)
            assert any(event.type == "analysis.progress" for event in progress.drain())

            study = await client.get(f"/api/studies/{run.study_id}")
            assert study.status_code == 200
            public_run = study.json()["runs"][0]
            assert analysis_id in study.json()["analyses"][run.run_id]
            assert "host_token_hash" not in public_run and "key_name" not in public_run
            assert "owner_id" not in public_run

            output = store.run(run.study_id, run.run_id).run_dir.analysis_dir(analysis_id)
            table_name = next((output / "tables").glob("*.json")).stem
            figure_name = next((output / "figures").glob("*.svg")).stem
            table = await client.get(
                f"/api/studies/{run.study_id}/analysis/{analysis_id}/tables/{table_name}"
            )
            figure = await client.get(
                f"/api/studies/{run.study_id}/analysis/{analysis_id}/figures/{figure_name}.svg"
            )
            narrative = await client.get(
                f"/api/studies/{run.study_id}/analysis/{analysis_id}/narrative.md"
            )
            prereg = await client.get(f"/api/studies/{run.study_id}/prereg.md")
            assert table.status_code == figure.status_code == narrative.status_code == 200
            assert prereg.status_code == 200
            assert "LLM-written summary (model qr-llm, prompt hash" in narrative.text
            assert "immutable" in table.headers["cache-control"]

            index = await client.get(
                f"/api/studies/{run.study_id}/analysis/{analysis_id}/index",
                params={"run_id": run.run_id},
            )
            assert index.status_code == 200, index.text
            assert table_name in index.json()["tables"]
            assert figure_name in index.json()["figures"]
            assert "missing controls preclude" in index.json()["plan"]["claim_rule"]
            assert index.json()["manifest"]["narrative"]["published"] is True
            for artifact in ("plan.json", "manifest.json"):
                response = await client.get(
                    f"/api/studies/{run.study_id}/analysis/{analysis_id}/{artifact}",
                    params={"run_id": run.run_id},
                )
                assert response.status_code == 200
            licence = await client.get(f"/api/studies/{run.study_id}/LICENSE-data")
            assert licence.status_code == 200
            assert "4.0" in licence.text
            assert "LICENSE-data" in licence.headers["content-disposition"]

            # A provider metadata canary must be stripped from the streamed archive.
            (output / "provider-canary.json").write_text(
                '{"provider_headers":{"Authorization":"secret"},"kept":true}\n',
                encoding="utf-8",
            )
            slim = await client.get(f"/api/studies/{run.study_id}/bundle.tar.zst?parts=slim")
            assert slim.status_code == 200
            assert f'"{run.study_id}-slim.tar.zst"' in slim.headers["content-disposition"]
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(slim.content)) as reader:
                slim_bytes = reader.read()
            with tarfile.open(fileobj=io.BytesIO(slim_bytes), mode="r:") as archive:
                slim_names = archive.getnames()
            assert f"{run.study_id}/SLIM.md" in slim_names
            left_out = ("tier0.jsonl", "tier0.jsonl.zst", ".eval")
            assert not [n for n in slim_names if n.endswith(left_out)]
            unknown = await client.get(f"/api/studies/{run.study_id}/bundle.tar.zst?parts=x")
            assert unknown.status_code == 400
            bundle = await client.get(f"/api/studies/{run.study_id}/bundle.tar.zst")
            assert bundle.status_code == 200
            assert f'"{run.study_id}.tar.zst"' in bundle.headers["content-disposition"]
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(bundle.content)) as reader:
                tar_bytes = reader.read()
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as archive:
                names = archive.getnames()
                assert any(name.endswith("/LICENSE-data") for name in names)
                canary = next(name for name in names if name.endswith("provider-canary.json"))
                extracted = archive.extractfile(canary)
                assert extracted is not None
                assert b"provider_headers" not in extracted.read()
                run_json = next(name for name in names if name.endswith("/run.json"))
                exported = archive.extractfile(run_json)
                assert exported is not None
                assert run.owner_id is not None
                assert run.owner_id.encode() not in exported.read()

            # An admin's withdrawal needs no approval (test_approvals.py holds that rule).
            app.state.qr.accounts.set_admin(run.owner_id, True)
            withdrawn = await client.post(
                f"/api/studies/{run.study_id}/withdraw",
                json={"reason": "Host requested withdrawal."},
                headers={"X-Host-Token": HOST_TOKEN},
            )
            assert withdrawn.status_code == 200, withdrawn.text
            after = store.run(run.study_id, run.run_id)
            assert after.read_run().withdrawn is True
            assert after.run_dir.withdrawn_md.is_file()
            assert after.run_dir.arms_dir.is_dir()  # data retained, never deleted


async def test_analysis_selection_and_actual_provenance(tmp_path: Path) -> None:
    store, run, app = _setup(tmp_path)
    directory = store.run(run.study_id, run.run_id).run_dir
    output = directory.analysis_dir("a_same_plan")
    (output / "tables").mkdir(parents=True)
    (output / "plan.json").write_text('{"claim_rule":"Frozen rule"}', encoding="utf-8")
    (output / "manifest.json").write_text('{"plan_hash":"hash"}', encoding="utf-8")
    (output / "tables" / "endpoint.json").write_text('{"run":"first"}', encoding="utf-8")
    second = run.model_copy(update={"run_id": "run_second", "kind": "full"})
    second_dir = store.create_run(second).run_dir.analysis_dir("a_same_plan")
    shutil.copytree(output, second_dir)
    (second_dir / "tables" / "endpoint.json").write_text('{"run":"second"}', encoding="utf-8")
    samples = directory.arm_card("qrng_supervised", "unpredictabench").generations_jsonl
    samples.write_text(
        "\n".join(
            json.dumps({"finish_reason": "stop", "provenance": provenance})
            for provenance in (
                {"source_label": "quantum", "quantum": True},
                {"source_label": "quantum", "quantum": True, "engine_fallback_delta": 1},
                {"source_label": "seeded_prng", "quantum": True},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        base = f"/api/studies/{run.study_id}/analysis/a_same_plan"
        assert (await client.get(f"{base}/index")).status_code == 404
        for record, expected in ((run, "first"), (second, "second")):
            response = await client.get(f"{base}/tables/endpoint", params={"run_id": record.run_id})
            assert response.json() == {"run": expected}
        for invalid in ("../run_second", "run_absent"):
            response = await client.get(f"{base}/index", params={"run_id": invalid})
            assert response.status_code == 404
        index = (await client.get(f"{base}/index", params={"run_id": run.run_id})).json()
        rows = {
            row["source_label"]: row
            for row in index["provenance"]
            if row["arm_id"] == "qrng_supervised"
        }
        assert rows["quantum"]["samples"] == 1
        assert rows["quantum"]["quantum"] is True
        assert rows["unverified"]["tainted_samples"] == 1
        assert rows["unverified"]["quantum"] is False
        assert rows["seeded_prng"]["quantum"] is False


async def test_a_study_frozen_with_a_resampled_arm_is_read_like_any_other(tmp_path: Path) -> None:
    """``prng_resample`` is a valid source: the frozen study validates and its rows keep their label."""
    store, run, app = _setup(tmp_path)
    study_dir = store.study(run.study_id)
    frozen = json.loads(study_dir.study_json.read_text(encoding="utf-8"))
    frozen["config"]["arms"].append(
        {"id": "pool", "model": "qr-llm", "sampling": "creative", "source": "prng_resample"}
    )
    frozen["config"]["conditioning"] = {"mode": "raw", "reference": "sliding"}
    frozen["config_hash"] = config_hash(StudyConfig.model_validate(frozen["config"]))
    study_dir.study_json.write_text(json.dumps(frozen), encoding="utf-8")

    loaded = load_frozen_study(study_dir)
    assert loaded.arms[-1].source == "prng_resample"
    assert loaded.arms[-1].source_label == "resampled_prng"
    assert loaded.conditioning is not None and loaded.conditioning.mode == "raw"

    directory = store.run(run.study_id, run.run_id).run_dir
    output = directory.analysis_dir("a_pool")
    (output / "tables").mkdir(parents=True)
    (output / "plan.json").write_text("{}", encoding="utf-8")
    (output / "manifest.json").write_text("{}", encoding="utf-8")
    rows = directory.arm_card("pool", "unpredictabench").generations_jsonl
    rows.parent.mkdir(parents=True)
    rows.write_text(
        json.dumps(
            {
                "sample_ref": "pool/unpredictabench/p/0",
                "finish_reason": "stop",
                "provenance": {"source_label": "resampled_prng", "quantum": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        study = await client.get(f"/api/studies/{run.study_id}")
        assert study.status_code == 200, study.text
        assert study.json()["study"]["config"]["arms"][-1]["source"] == "prng_resample"
        health = await client.get(f"/api/runs/{run.run_id}/health")
        assert health.status_code == 200, health.text
        index = await client.get(f"/api/studies/{run.study_id}/analysis/a_pool/index")
        assert index.status_code == 200, index.text
        ledger = [row for row in index.json()["provenance"] if row["arm_id"] == "pool"]
        assert [(row["source_label"], row["quantum"]) for row in ledger] == [
            ("resampled_prng", False)
        ]


async def test_a_study_stored_with_retired_hash_conditioning_is_listed_not_read(
    tmp_path: Path,
) -> None:
    """Requirements 5.14: one unreadable stored study does not break the pages; nothing moves."""
    store, run, app = _setup(tmp_path)
    # A second study, frozen and run before the retirement, with the old block written in place.
    old_config = yaml.safe_load((REPO_ROOT / "studies" / "study1.yaml").read_text(encoding="utf-8"))
    old_config["title"] = "A study from the hash era"
    old_dir = store.freeze_study(StudyConfig.model_validate(old_config), "# Old preregistration\n")
    old_run = store.create_run(
        run.model_copy(update={"run_id": "run_hash_era", "study_id": old_dir.study_id})
    ).read_run()
    frozen = json.loads(old_dir.study_json.read_text(encoding="utf-8"))
    frozen["config"]["conditioning"] = {
        "mode": "hash_truncate",
        "hash": "sha256",
        "in_bytes": 128,
        "keep_bytes": 16,
    }
    old_dir.study_json.write_text(json.dumps(frozen), encoding="utf-8")
    before = {p: p.read_bytes() for p in old_dir.path.rglob("*") if p.is_file()}

    with pytest.raises(UnreadableStudyError) as refused:
        load_frozen_study(old_dir)
    assert RETIRED_CONDITIONING_NOTE in str(refused.value)
    assert RETIREMENT_MESSAGE in str(refused.value)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        old = await client.get(f"/api/studies/{old_dir.study_id}")
        assert old.status_code == 200, old.text
        assert old.json()["unreadable"] == "cannot be read: made with retired hash conditioning"
        assert [r["run_id"] for r in old.json()["runs"]] == [old_run.run_id]
        health = await client.get(f"/api/runs/{old_run.run_id}/health")
        assert health.status_code == 200, health.text
        good = await client.get(f"/api/studies/{run.study_id}")
        assert good.status_code == 200, good.text
        assert good.json()["unreadable"] is None

    # Every run is still listed, and the old study's files are the bytes they were.
    assert {r.run_id for r in store.list_runs()} == {run.run_id, old_run.run_id}
    assert {p: p.read_bytes() for p in old_dir.path.rglob("*") if p.is_file()} == before


def test_a_run_row_that_cannot_be_read_is_left_out_of_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run, _app = _setup(tmp_path)
    rows = store.index.list_runs()
    bad = {**rows[0], "run_id": "run_unreadable", "kind": "retired"}
    monkeypatch.setattr(store.index, "list_runs", lambda **_kw: [*rows, bad])
    assert [r.run_id for r in store.list_runs()] == [run.run_id]


# ── the report of a study's decision module ──────────────────────────────────


async def test_the_analysis_of_a_study_with_a_decision_module_holds_its_report(
    tmp_path: Path,
) -> None:
    """After the statistics the module's report is computed, stored beside the tables, listed
    in the index and served; the bundle holds it."""
    store, run, app = _setup(tmp_path, decision={"threshold": 0.05})
    async with app.router.lifespan_context(app):
        live = app.state.qr.live_run(run.run_id)
        progress = live.bus.subscribe()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            started = await client.post(
                f"/api/runs/{run.run_id}/analyse", headers={"X-Host-Token": HOST_TOKEN}
            )
            assert started.status_code == 202, started.text
            analysis_id = started.json()["analysis_id"]
            await _wait_complete(client, run.run_id)
            stages = [
                (event.data["stage"], event.data["status"])
                for event in progress.drain()
                if event.type == "analysis.progress"
            ]
            assert ("study_report", "running") in stages
            assert ("study_report", "complete") in stages
            # After the statistics and before the summary.
            assert stages.index(("statistics", "complete")) < stages.index(
                ("study_report", "running")
            )
            assert stages.index(("study_report", "complete")) < stages.index(
                ("narrative", "running")
            )

            base = f"/api/studies/{run.study_id}/analysis/{analysis_id}"
            index = (await client.get(f"{base}/index", params={"run_id": run.run_id})).json()
            report = index["study_report"]
            assert report["status"] == "complete" and report["module"] == "fake_decision"
            assert report["title"] == "A fake decision" and report["summary"] == "summary.md"
            assert report["files"] == ["numbers.json", "summary.md"]
            assert report["figures"] == ["one"] and report["partial"] is None
            # The module's files are not the harness's tables or figures.
            assert "numbers" not in index["tables"] and "one" not in index["figures"]

            summary = await client.get(f"{base}/study-report/summary.md")
            assert summary.status_code == 200 and "# A fake decision" in summary.text
            assert summary.headers["content-type"].startswith("text/markdown")
            numbers = (await client.get(f"{base}/study-report/numbers.json")).json()
            assert numbers["threshold"] == 0.05 and numbers["tables"] == index["tables"]
            figure = await client.get(f"{base}/study-report/figures/one.svg")
            assert figure.status_code == 200
            assert figure.headers["content-type"].startswith("image/svg+xml")
            # Only what the record lists is served: not the record, no other file, no path.
            for name in ("report.json", "plan.json", "ghost.md", "summary.txt", "..%2Fplan.json"):
                assert (await client.get(f"{base}/study-report/{name}")).status_code == 404, name
            assert (await client.get(f"{base}/study-report/figures/two.svg")).status_code == 404

            archive = await client.get(f"/api/studies/{run.study_id}/bundle.tar.zst")
            assert archive.status_code == 200
    raw = zstandard.ZstdDecompressor().decompressobj().decompress(archive.content)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        members = tar.getnames()
    stored = f"{run.study_id}/runs/{run.run_id}/analysis/{analysis_id}/study_report"
    for name in ("report.json", "summary.md", "numbers.json", "figures/one.svg"):
        assert f"{stored}/{name}" in members, name
    del store


async def test_a_decision_report_that_fails_leaves_the_analysis_standing(tmp_path: Path) -> None:
    store, run, app = _setup(tmp_path, decision={"fail": "the constants do not fit"})
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        started = await client.post(
            f"/api/runs/{run.run_id}/analyse", headers={"X-Host-Token": HOST_TOKEN}
        )
        analysis_id = started.json()["analysis_id"]
        await _wait_complete(client, run.run_id)
        base = f"/api/studies/{run.study_id}/analysis/{analysis_id}"
        index = (await client.get(f"{base}/index", params={"run_id": run.run_id})).json()
        assert index["tables"] and index["manifest"]["narrative"]["published"] is True
        report = index["study_report"]
        assert report["status"] == "failed" and "the constants do not fit" in report["reason"]
        assert report["files"] == [] and report["figures"] == []
        assert (await client.get(f"{base}/study-report/summary.md")).status_code == 404
    del store


async def test_the_decision_report_of_a_partial_analysis_is_marked(tmp_path: Path) -> None:
    store, run, app = _setup(tmp_path, state="paused", decision={"threshold": 0.05})
    async with app.router.lifespan_context(app):
        live = app.state.qr.live_run(run.run_id)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            started = await client.post(
                f"/api/runs/{run.run_id}/analyse", headers={"X-Host-Token": HOST_TOKEN}
            )
            analysis_id = started.json()["analysis_id"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and live.partial_analysis_running:
                await asyncio.sleep(0.02)
            assert not live.partial_analysis_running
            base = f"/api/studies/{run.study_id}/analysis/{analysis_id}"
            index = (await client.get(f"{base}/index", params={"run_id": run.run_id})).json()
            report = index["study_report"]
            assert report["status"] == "complete"
            assert report["partial"]["run_state"] == "paused"
            assert "Not a result of the study" in report["partial"]["note"]
            summary = await client.get(f"{base}/study-report/summary.md")
            assert summary.text.startswith("Not a result: the run is paused.")
            # Computed again when the run has more replies: never cached for good.
            assert "immutable" not in summary.headers["cache-control"]
    del store


async def test_a_study_without_a_decision_module_has_no_report(tmp_path: Path) -> None:
    store, run, app = _setup(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        started = await client.post(
            f"/api/runs/{run.run_id}/analyse", headers={"X-Host-Token": HOST_TOKEN}
        )
        analysis_id = started.json()["analysis_id"]
        await _wait_complete(client, run.run_id)
        base = f"/api/studies/{run.study_id}/analysis/{analysis_id}"
        index = (await client.get(f"{base}/index", params={"run_id": run.run_id})).json()
        assert index["study_report"] is None
        assert (await client.get(f"{base}/study-report/summary.md")).status_code == 404
        study = (await client.get(f"/api/studies/{run.study_id}")).json()
        assert study["registration"] is False
        assert (await client.get(f"/api/studies/{run.study_id}/registration.md")).status_code == 404
    del store
