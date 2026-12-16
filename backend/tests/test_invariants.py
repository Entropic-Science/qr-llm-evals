"""One test per invariant of ``AGENTS.md`` that had none which fails when it is broken.

Most invariants are held by the tests of the module that enforces them; the table in
``AGENTS.md`` ("Tests") names those. The tests here are the ones that belong to no single
module: a rule about what no part of the package may do (delete, read the environment, start
a run), or about a whole run from the browser's request to the files on disk.

Each test names its invariant in its docstring. A test of this file is never removed or
weakened; a new invariant gets its test here.
"""

from __future__ import annotations

import ast
import functools
import inspect
import io
import json
import re
import tarfile
from collections.abc import AsyncIterator
from dataclasses import fields
from pathlib import Path
from typing import Any, get_args

import httpx
import pytest
import zstandard

import results_helpers

# The app with its stub engine and stub judge. It lives in ``test_api.py`` for now; the names
# are stable because five test modules import them.
from api_helpers import ANTHROPIC_SECRET, API, GOOD_KEY, Harness, _study_dict, _wait_state
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.verify import sha256_hex
from qr_llm_evals.models.envelope import SampleContext, build_envelope
from qr_llm_evals.models.schema import Arm, Conditioning, Source
from qr_llm_evals.store.schema import TaintKind
from results_helpers import HOST_TOKEN as RESULTS_HOST_TOKEN
from results_helpers import results_app, wait_complete
from stub_engine import ref_of

SRC = Path(__file__).resolve().parents[1] / "src" / "qr_llm_evals"


@functools.cache
def _modules() -> tuple[tuple[str, ast.Module], ...]:
    """Every module of the package as ``(path relative to the package, syntax tree)``."""
    return tuple(
        (path.relative_to(SRC).as_posix(), ast.parse(path.read_text(encoding="utf-8")))
        for path in sorted(SRC.rglob("*.py"))
    )


# ── invariant 1: the harness owns the sampling envelope ──────────────────────

CTX = SampleContext(
    card_id="creative_diversity", prompt_id="p0001", epoch=0, max_tokens=512, thinking=False
)


def _arm(source: str) -> Arm:
    extra: dict[str, Any] = {}
    if source in {"prng_seeded", "prng_epsilon", "prng_uniform", "prng_resample", "prng_markov"}:
        extra["study_seed"] = 7
    if source == "prng_epsilon":
        extra["epsilon"] = 0.03
    base = {"id": "arm", "model": "qr-llm", "sampling": "creative", "source": source}
    return Arm.model_validate({**base, **extra})


@pytest.mark.parametrize("source", [s for s in get_args(Source) if s != "provider"])
@pytest.mark.parametrize("conditioning", [Conditioning()], ids=["aes"])
def test_only_the_bent_control_arm_carries_a_reference_mean(
    source: str, conditioning: Conditioning | None
) -> None:
    """Invariant 1: ``qr_population_mean`` is set on the biased (ε) control arm and no other.

    An arm that is compared as quantum against pseudo-random with a bent reference mean would
    have every ``u`` shifted, and the comparison would measure the shift.
    """
    envelope = build_envelope(_arm(source), CTX, conditioning=conditioning)
    assert ("qr_population_mean" in envelope) is (source == "prng_epsilon"), envelope


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    keys_file = tmp_path / "api-keys.json"
    keys_file.write_text(
        json.dumps([{"name": "alice", "key_sha256": sha256_hex(GOOD_KEY)}]), encoding="utf-8"
    )
    return load_settings(
        {
            "QR_EVALS_ALLOW_KEY_LAUNCH": "1",
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(keys_file),
            "QR_EVALS_MAX_INFLIGHT": "2",
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
            "QR_EVALS_TOKEN_LOG_DIR": str(tmp_path / "token-log"),
            "QR_EVALS_SHUTDOWN_DRAIN_S": "0",
        }
    )


@pytest.fixture
async def harness(settings: Settings) -> AsyncIterator[Harness]:
    h = Harness(settings)
    async with h.app.router.lifespan_context(h.app):
        yield h


@pytest.fixture
async def client(harness: Harness) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=harness.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


AUTH = {"Authorization": f"Bearer {GOOD_KEY}"}


def _with_arm_key(key: str, value: Any) -> dict[str, Any]:
    study = _study_dict()
    study["arms"][0][key] = value
    return study


#: Every place a browser could try to put a sampling key of its own into a launch.
SMUGGLED: dict[str, dict[str, Any]] = {
    "beside the study": {"config": _study_dict(), "vllm_xargs": {"qr_seed": 1}},
    "as a top-level key": {"config": _study_dict(), "qr_entropy_source_type": "system"},
    "in the study": {"config": _study_dict(vllm_xargs={"qr_seed": 1})},
    "on an arm": {"config": _with_arm_key("qr_seed", 1)},
    "as an arm's xargs": {"config": _with_arm_key("vllm_xargs", {"qr_population_mean": 120.0})},
    "in a card's overrides": {
        "config": _study_dict(cards=[{"card_id": "stub_free", "overrides": {"qr_sample_count": 1}}])
    },
    "in a card's sampling": {
        "config": _study_dict(
            cards=[{"card_id": "stub_free", "overrides": {"vllm_xargs": {"qr_top_p": 0.5}}}]
        )
    },
}


@pytest.mark.parametrize("where", sorted(SMUGGLED))
async def test_a_launch_cannot_carry_a_sampling_key(
    harness: Harness, client: httpx.AsyncClient, where: str
) -> None:
    """Invariant 1: a ``qr_*`` key sent by the browser is refused, never forwarded."""
    body = {"kind": "pilot", "provider_keys": {"anthropic": ANTHROPIC_SECRET}, **SMUGGLED[where]}
    refused = await client.post(f"{API}/runs", json=body, headers=AUTH)
    assert refused.status_code in (400, 422), (where, refused.text)
    assert harness.store.study_ids() == [], "a refused launch froze a study"
    assert harness.engine.requests == []


async def test_every_request_of_a_run_carries_the_envelope_the_harness_built(
    harness: Harness, client: httpx.AsyncClient
) -> None:
    """Invariant 1: what the engine is sent is ``build_envelope`` of the arm, key for key."""
    body = {
        "config": _study_dict(),
        "kind": "pilot",
        "provider_keys": {"anthropic": ANTHROPIC_SECRET},
    }
    launched = (await client.post(f"{API}/runs", json=body, headers=AUTH)).json()
    host = {"X-Host-Token": launched["host_token"]}
    started = await client.post(
        f"{API}/runs/{launched['run_id']}/control", json={"action": "start"}, headers=host
    )
    assert started.status_code == 200, started.text
    await _wait_state(client, launched["run_id"], {"complete"})

    study = harness.store.load_study(launched["study_id"])
    arms = {arm.id: arm for arm in study.arms}
    assert len(harness.engine.requests) == 24
    for sent in harness.engine.requests:
        arm_id, card_id, prompt_id, epoch, *told = ref_of(sent).split("/")
        ctx = SampleContext(
            card_id=card_id,
            prompt_id=prompt_id,
            epoch=int(epoch),
            max_tokens=sent["max_tokens"],
            thinking=False,
            told_condition=told[0] if told else None,
        )
        expected = build_envelope(arms[arm_id], ctx, conditioning=study.conditioning)
        sampling = {k: v for k, v in sent["vllm_xargs"].items() if k in expected}
        assert sampling == expected, sent["request_id"]
        # What else the harness adds names the reply, its token log and its class of request
        # (``token_log_xargs``, ``reply_id_xargs``, ``request_class_xargs``); none steers a draw.
        others = set(sent["vllm_xargs"]) - set(expected)
        assert others <= {"qr_request_id", "qr_token_log", "qr_request_class"}, others


# ── invariant 3: keys are never persisted ────────────────────────────────────


async def test_no_key_of_a_whole_run_reaches_a_file_an_event_or_the_bundle(
    harness: Harness, client: httpx.AsyncClient, settings: Settings
) -> None:
    """Invariant 3: the launch key and the judge key of a run that ran to its end are nowhere.

    ``test_run_secrets.py`` holds the error paths of the orchestrator. This is the plain path,
    through the routes: launch, start, generation, judge phase, the stream, the bundle.
    """
    body = {
        "config": _study_dict(),
        "kind": "pilot",
        "provider_keys": {"anthropic": ANTHROPIC_SECRET},
    }
    launched = (await client.post(f"{API}/runs", json=body, headers=AUTH)).json()
    run_id, study_id = launched["run_id"], launched["study_id"]
    live = harness.state.live_run(run_id)
    stream = live.bus.subscribe()
    host = {"X-Host-Token": launched["host_token"]}
    started = await client.post(
        f"{API}/runs/{run_id}/control", json={"action": "start"}, headers=host
    )
    assert started.status_code == 200, started.text
    view = await _wait_state(client, run_id, {"complete"})
    assert harness.judge.calls, "the judge was never asked, so its key was never used"

    secrets = {
        "judge key": ANTHROPIC_SECRET,
        "launch key": GOOD_KEY,
        "host token": launched["host_token"],
    }

    def found_in(blob: bytes) -> list[str]:
        return [name for name, secret in secrets.items() if secret.encode() in blob]

    files = [path for path in Path(settings.data_dir).rglob("*") if path.is_file()]
    assert any(path.name == "run.json" for path in files)
    assert any(path.name.startswith("index.sqlite") for path in files)
    for path in files:
        assert not found_in(path.read_bytes()), path

    events = stream.drain()
    assert {event.type for event in events} >= {"run.state", "sample.started", "sample.finished"}
    for event in events:
        assert not found_in(json.dumps(event.data, default=str).encode()), event.type

    assert not found_in(json.dumps(view).encode())
    bundle = await client.get(f"{API}/studies/{study_id}/bundle.tar.zst")
    assert bundle.status_code == 200, bundle.text
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(bundle.content)) as reader:
        archive = reader.read()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        assert any(m.name.endswith("run.json") for m in members)
        for member in members:
            extracted = tar.extractfile(member)
            assert extracted is not None
            assert not found_in(extracted.read()), member.name


# ── invariant 4: paid-for artifacts are never removed ────────────────────────

DELETERS = frozenset({"remove", "unlink", "rmdir", "removedirs", "rmtree", "send2trash"})
#: Method names that delete whatever object they are called on. ``remove`` is left out here:
#: lists and sets have one too.
DELETING_METHODS = frozenset({"unlink", "rmdir", "rmtree", "removedirs"})
#: The modules that delete, and what. Each file they remove is derived and can be made again;
#: none is a run's artifact.
MAY_DELETE = {
    "api/bundles.py": "a built bundle that a newer build replaced",
    "assets/fetch.py": "a partial download of a dataset",
    "analysis/study_module.py": "a study's own report, before it is computed again",
}


def _deletions(tree: ast.Module) -> list[str]:
    found: list[str] = []
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"os", "shutil", "send2trash"}:
            for alias in node.names:
                if alias.name in DELETERS:
                    imported.add(alias.asname or alias.name)
                    found.append(f"{node.lineno}: from {node.module} import {alias.name}")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        dotted = ast.unparse(func)
        by_module = dotted in {f"{mod}.{name}" for mod in ("os", "shutil") for name in DELETERS}
        by_method = isinstance(func, ast.Attribute) and func.attr in DELETING_METHODS
        by_name = isinstance(func, ast.Name) and func.id in imported
        if by_module or by_method or by_name:
            found.append(f"{node.lineno}: {dotted}(...)")
    return found


def test_the_scan_for_deletions_sees_every_spelling() -> None:
    """The scan itself: each way to delete a file is found, and a list's ``remove`` is not."""
    spellings = {
        "import os\nos.remove(p)": 1,
        "import os\nos.unlink(p)": 1,
        "import shutil\nshutil.rmtree(p)": 1,
        "from os import remove\nremove(p)": 2,
        "from shutil import rmtree as wipe\nwipe(p)": 2,
        "path.unlink(missing_ok=True)": 1,
        "path.rmdir()": 1,
        "items.remove(x)\nseen.discard(x)\npath.rename(q)": 0,
    }
    for source, expected in spellings.items():
        assert len(_deletions(ast.parse(source))) == expected, source


def test_no_module_deletes_a_file_but_the_ones_that_remove_derived_files() -> None:
    """Invariant 4: nothing in the package removes a file, whatever layer it is in.

    ``test_store.py`` holds the store package. A run's files are also within reach of the
    runner, the analysis and the routes, so the rule is held for all of them here.
    """
    offenders = {name: found for name, tree in _modules() if (found := _deletions(tree))}
    assert {name: found for name, found in offenders.items() if name not in MAY_DELETE} == {}
    # The scan found the deleters it knows: a scan that finds nothing would pass anything.
    assert {"api/bundles.py", "assets/fetch.py"} <= set(offenders)


# ── invariant 5: numbers come from scripts ───────────────────────────────────


async def test_a_narrative_with_a_number_of_its_own_is_withheld_by_the_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariant 5: a summary that states a number no table holds is not published.

    ``test_narrative.py`` holds the checker. This holds that the analysis route acts on what
    the checker finds.
    """

    def invents(request: httpx.Request) -> httpx.Response:
        text = "The quantum arm scored 0.4242 higher than the controls."
        message = {"role": "assistant", "content": text}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    monkeypatch.setattr(results_helpers, "_narrative", invents)
    store, run, app = results_app(tmp_path)
    async with app.router.lifespan_context(app):  # type: ignore[attr-defined]
        live = app.state.qr.live_run(run.run_id)  # type: ignore[attr-defined]
        progress = live.bus.subscribe()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
            base_url="http://test",
        ) as client:
            started = await client.post(
                f"/api/runs/{run.run_id}/analyse",
                headers={"X-Host-Token": RESULTS_HOST_TOKEN},
            )
            assert started.status_code == 202, started.text
            analysis_id = started.json()["analysis_id"]
            await wait_complete(client, run.run_id)
            index = await client.get(
                f"/api/studies/{run.study_id}/analysis/{analysis_id}/index",
                params={"run_id": run.run_id},
            )
            narrative = await client.get(
                f"/api/studies/{run.study_id}/analysis/{analysis_id}/narrative.md"
            )
    recorded = index.json()["manifest"]["narrative"]
    assert recorded["published"] is False
    assert recorded["offending_numbers"] == ["0.4242"]
    assert "0.4242 higher than the controls" not in narrative.text
    assert "withheld" in narrative.text.lower()
    told = [e.data for e in progress.drain() if e.data.get("stage") == "narrative"]
    assert told[-1]["status"] == "withheld" and told[-1]["offending_numbers"] == ["0.4242"]


# ── invariant 6: only an explicit start or resume leads into running ─────────


def _calls(tree: ast.Module, method: str, receiver_ends: str) -> list[int]:
    """Lines that call ``<something>.<method>()`` on a receiver whose name ends as given."""
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
        and ast.unparse(node.func.value).endswith(receiver_ends)
    ]


def test_only_the_host_routes_start_or_resume_a_run() -> None:
    """Invariant 6: no timer, watchdog, notice or start-up code lets a run generate.

    A run's ``RunControl`` is started and resumed by the registry, on a host's request, and by
    ``run_headless`` for a command-line run. A supervised session enters ``running`` in
    ``SessionController._start`` only. A new caller anywhere else fails here by name.
    """
    starts: dict[str, int] = {}
    resumes: dict[str, int] = {}
    session_running: dict[str, int] = {}
    for name, tree in _modules():
        if found := _calls(tree, "start", "control"):
            starts[name] = len(found)
        if found := _calls(tree, "resume", "control"):
            resumes[name] = len(found)
        hits = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) in {"self._set_state", "orch._set_state"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "running"
        ]
        if hits and name.startswith("supervised/"):
            session_running[name] = len(hits)
    assert starts == {"api/registry.py": 1, "runner/headless.py": 1}, starts
    assert resumes == {"api/registry.py": 1}, resumes
    assert session_running == {"supervised/session.py": 1}, session_running

    # Nothing that runs on a timer or at start-up names the registry's way into running.
    for name, tree in _modules():
        if name.startswith(("notify/", "runner/watchdog", "api/notices")):
            words = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
            assert not words & {"resume", "start_run", "entering"}, name


# ── invariant 8: config.py is the only reader of the environment ─────────────


def test_no_module_but_config_reaches_the_environment_by_any_spelling() -> None:
    """Invariant 8: ``os.environ`` and ``os.getenv`` are imported and used in ``config.py`` only.

    ``test_env_reference.py`` looks for the text ``os.environ``; ``from os import environ``
    reads the environment without it.
    """
    offenders: list[str] = []
    for name, tree in _modules():
        if name == "config.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "os":
                bad = {alias.name for alias in node.names} & {"environ", "getenv", "putenv"}
                offenders += [f"{name}:{node.lineno}: from os import {b}" for b in sorted(bad)]
            if isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv", "putenv"}:
                offenders.append(f"{name}:{node.lineno}: {ast.unparse(node)}")
    assert offenders == []


def test_every_setting_config_reads_is_found_whatever_the_layout_of_the_call() -> None:
    """Invariant 8: a setting read by a call that is split over lines still needs its row.

    The names are taken from the syntax tree of ``config.py``: the first string argument of
    every ``_env_*`` helper call. ``infra/ENV_REFERENCE.md`` must name each of them.
    """
    tree = ast.parse((SRC / "config.py").read_text(encoding="utf-8"))
    read = {
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id.startswith("_env_")
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    }
    assert len(read) >= 30, "the helper calls of config.py were not found"
    reference = (SRC.parents[2] / "infra" / "ENV_REFERENCE.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\|\s*`([A-Z][A-Z0-9_]*)`\s*\|", reference, flags=re.MULTILINE))
    assert sorted(read - rows) == []


# ── invariant 11: a flag is not an exclusion; the fallback rule is blind ─────


def test_a_sample_is_excluded_for_one_of_four_taints_and_no_other() -> None:
    """Invariant 11: exclusions stay with the four taint kinds; a check adds no fifth."""
    assert set(get_args(TaintKind)) == {
        "engine_fallback",
        "qrng_degraded",
        "stateless_row",
        "stream_error",
    }


def test_the_fallback_rule_is_given_the_tally_and_the_number_of_the_reply_only() -> None:
    """Invariants 2 and 11: the one rule that generates a completed reply again is blind.

    It takes the counts of the reply's own token records and which reply of the sample it is.
    A parameter for the text, its length or a score would let the outcome decide what is kept.
    """
    assert list(inspect.signature(rc.fallback_verdict).parameters) == ["tally", "attempt"]
    assert [field.name for field in fields(rc.EntropyTally)] == ["tokens", "fallback", "off_card"]

    calls: list[tuple[str, ast.Call]] = [
        (name, node)
        for name, tree in _modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute | ast.Name)
        and ast.unparse(node.func).endswith("fallback_verdict")
    ]
    assert [name for name, _ in calls] == ["runner/reply.py"]
    (_, call) = calls[0]
    assert [ast.unparse(arg) for arg in call.args] == ["tally", "attempt"] and not call.keywords
