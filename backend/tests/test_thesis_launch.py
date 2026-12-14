"""Launching the real study files: Study 1 and the thesis study through
``POST /runs``, and the thesis launch script (lock, pilot, launch) against the
app with the real eval registry.

The readiness check of the app is a stand-in each test steers
(``readiness_helpers.StubReadiness``): what is tested here is what the script
does with the server's answer. The check itself is in ``test_readiness*.py``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from starlette.testclient import TestClient

from qr_llm_evals.api.app import create_app
from qr_llm_evals.api.ratelimit import TokenBucketLimiter
from qr_llm_evals.cards import REPO_ROOT
from qr_llm_evals.cards.prerequisites import MissingPrerequisite
from qr_llm_evals.config import load_settings
from qr_llm_evals.keys.verify import sha256_hex
from qr_llm_evals.prereg import prereg_hash
from readiness_helpers import StubReadiness

STUDY_DIR = REPO_ROOT / "studies" / "thesis_prompt_or_physics"
#: The thesis template with the raw path (shelved 2026-12-12): the harness still runs a
#: study file with raw arms, so the two-path logic is tested on this copy.
TWO_PATHS = Path(__file__).resolve().parent / "fixtures" / "thesis_study_two_paths.yaml"
sys.path.insert(0, str(STUDY_DIR))

import thesis_launch  # noqa: E402

API_KEY = "qrk_" + "thesis_launch_0123456789abcd"
PASSWORD = "correct horse battery"
JUDGE_KEY = "sk-ant-" + "api03-thesis-launch-0123456789"
SETTINGS_FILE = STUDY_DIR / "settings.json"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    keys_file = tmp_path / "api-keys.json"
    keys_file.write_text(
        json.dumps([{"name": "alice", "key_sha256": sha256_hex(API_KEY)}]), encoding="utf-8"
    )
    settings = load_settings(
        {
            "QR_EVALS_DATA_DIR": str(tmp_path / "data"),
            "QR_EVALS_KEYS_FILE": str(keys_file),
            "QR_EVALS_VLLM_ORIGIN": "http://stub",
        }
    )
    app = create_app(
        settings,  # the real eval registry and model catalogue
        limiter=TokenBucketLimiter(rate_per_s=1000.0, burst=1000),
        engine_transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"status": "ok"})),
        readiness_checker=StubReadiness(),
    )
    with TestClient(app) as test_client:
        signup = test_client.post(
            "/api/auth/signup",
            json={"username": "alice", "password": PASSWORD, "api_key": API_KEY},
        )
        assert signup.status_code == 201, signup.text
        test_client.headers["X-Test-Session"] = signup.json()["session_token"]
        yield test_client


def _auth(client: TestClient) -> dict[str, str]:
    return {"Authorization": f"Bearer {client.headers['X-Test-Session']}"}


def _readiness(client: TestClient) -> StubReadiness:
    """The app's readiness check, to steer what the next check finds."""
    checker = client.app.state.qr.readiness_checker  # type: ignore[attr-defined]
    assert isinstance(checker, StubReadiness)
    return checker


#: Something an eval needs that the server lacks: the script's own finding, which --force overrides.
MISSING = MissingPrerequisite(
    card="aime2026",
    kind="dataset",
    name="aime2026",
    needed_for="prompts",
    fix="Run `python -m qr_llm_evals.assets fetch aime2026` on this machine.",
)


def _thesis_study(tmp_path: Path) -> Path:
    """The thesis template with its placeholders filled in, as the runbook asks."""
    config = yaml.safe_load(TWO_PATHS.read_text(encoding="utf-8"))
    config["authors"] = ["Test Author", "Entropic Science"]
    config["contact"] = "study@example.invalid"
    config["expectations"] = (
        str(config["expectations"])
        .replace("FILL-IN-BEFORE-REGISTRATION", thesis_launch.settings_sha256(SETTINGS_FILE))
        .replace("REPLACE_WITH_THE_THEORY_AUTHORS_PREDICTIONS", "no difference between sources")
    )
    # The raw reference, registered once both cards are characterised (runbook).
    config["conditioning"]["window_draws"] = 4096
    config["conditioning"]["fingerprints"] = {config["conditioning"]["card"]: "a" * 64}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _files(tmp_path: Path) -> list[str]:
    password = tmp_path / "password"
    password.write_text(PASSWORD, encoding="utf-8")
    return [
        "--api", "http://testserver",
        "--username", "alice",
        "--password-file", str(password),
        "--settings", str(SETTINGS_FILE),
    ]  # fmt: skip


def _judge_key_file(tmp_path: Path) -> str:
    path = tmp_path / "judge-key"
    path.write_text(JUDGE_KEY + "\n", encoding="utf-8")
    return str(path)


def _run_record(client: TestClient, run_id: str) -> dict[str, Any]:
    record: dict[str, Any] = client.get(f"/api/runs/{run_id}").json()["run"]
    return record


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── the study files launch as written ────────────────────────────────────────


@pytest.mark.parametrize(
    "study", ["studies/study1.yaml", "studies/thesis_prompt_or_physics/smoke.yaml"]
)
def test_a_study_naming_the_derived_cards_can_be_launched(client: TestClient, study: str) -> None:
    config = yaml.safe_load((REPO_ROOT / study).read_text(encoding="utf-8"))
    assert any(c["card_id"].startswith("tier0_") for c in config["cards"])
    launched = client.post(
        "/api/runs",
        json={"config": config, "kind": "pilot", "provider_keys": {"anthropic": JUDGE_KEY}},
        headers=_auth(client),
    )
    assert launched.status_code == 201, launched.text
    assert _run_record(client, launched.json()["run_id"])["state"] == "created"


def test_a_pilot_on_the_controls_registers_no_design() -> None:
    """The template has a design block, and a design needs a quantum arm that runs."""
    config = yaml.safe_load((STUDY_DIR / "study.yaml").read_text(encoding="utf-8"))
    assert config["design"]["confirmatory"]
    pilot = thesis_launch.pilot_config(config)
    assert "design" not in pilot and "design" in config
    assert all(a["availability"] == "unavailable" for a in pilot["arms"] if a["source"] == "qrng")
    from qr_llm_evals.models.schema import StudyConfig

    pilot["expectations"] = str(pilot["expectations"]).replace("TO_BE_CONFIRMED", "Confirmed")
    assert StudyConfig.model_validate(pilot).design is None


def test_the_thesis_template_is_launched_only_once_its_evals_are_confirmed(
    client: TestClient,
) -> None:
    """The template's evals and sizes are a proposal, and a launch would freeze them: the
    server refuses the file as written and takes it once the mark is replaced."""
    config = yaml.safe_load((STUDY_DIR / "study.yaml").read_text(encoding="utf-8"))
    body = {"config": config, "kind": "full", "provider_keys": {"anthropic": JUDGE_KEY}}
    refused = client.post("/api/runs", json=body, headers=_auth(client))
    assert refused.status_code == 400, refused.text
    error = refused.json()["error"]
    assert error["param"] == "config"
    assert "expectations still holds the mark TO_BE_CONFIRMED" in error["message"]
    assert client.app.state.qr.store.study_ids() == []  # type: ignore[attr-defined]
    # The lock of the script refuses it for the same reason, before it asks the server.
    assert "TO_BE_CONFIRMED" in thesis_launch.placeholders_in(config)

    config["expectations"] = str(config["expectations"]).replace(
        "TO_BE_CONFIRMED: the evals of this study and their sizes are the template's proposal "
        "and have not been confirmed; this sentence is removed when they are, and no "
        "pre-registration of the study is frozen while it stands.",
        "The evals of this study and their sizes were confirmed on the date of this file.",
    )
    assert "TO_BE_CONFIRMED" not in json.dumps(config)
    launched = client.post("/api/runs", json={**body, "config": config}, headers=_auth(client))
    assert launched.status_code == 201, launched.text
    frozen = client.app.state.qr.store.load_study(launched.json()["study_id"])  # type: ignore[attr-defined]
    assert [arm.source for arm in frozen.arms] == ["qrng"] * 3 + ["prng_uniform"] * 3


def test_a_planned_card_still_cannot_be_launched(client: TestClient) -> None:
    # The registry has no planned eval any more, so one is made from a copy.
    cards = client.app.state.qr.cards  # type: ignore[attr-defined]
    cards["livecodebench"] = cards["livecodebench"].model_copy(
        update={"status": "planned", "selectable": False}
    )
    config = yaml.safe_load((REPO_ROOT / "studies/study1.yaml").read_text(encoding="utf-8"))
    config["cards"] = [{"card_id": "livecodebench"}]
    refused = client.post(
        "/api/runs",
        json={"config": config, "kind": "pilot", "provider_keys": {"anthropic": JUDGE_KEY}},
        headers=_auth(client),
    )
    assert refused.status_code == 400
    assert "livecodebench" in refused.json()["error"]["message"]


# ── the launch script ────────────────────────────────────────────────────────


def test_lock_then_launch_freezes_the_registered_preregistration(
    client: TestClient, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    study = _thesis_study(tmp_path)
    lock = tmp_path / "registration"
    base = [*_files(tmp_path), "--study", str(study)]
    checker = _readiness(client)

    # What the server would refuse the launch for stops the lock, and no option overrides it.
    checker.fields["tier0_source"] = "api_logprobs"
    for force in ([], ["--force"]):
        with pytest.raises(SystemExit, match="the server would refuse: .*token log is not"):
            thesis_launch.run([*base, "lock", "--out", str(lock), *force], client=client)
    assert not lock.exists()
    del checker.fields["tier0_source"]

    # What the script adds to that (an eval lacks something on the server) --force overrides.
    checker.fields["prerequisites"] = [MISSING]
    with pytest.raises(SystemExit, match=r"aime2026 lacks dataset aime2026 .*--force overrides"):
        thesis_launch.run([*base, "lock", "--out", str(lock)], client=client)
    assert not lock.exists()
    assert thesis_launch.run([*base, "lock", "--out", str(lock), "--force"], client=client) == 0
    del checker.fields["prerequisites"]

    hashes = json.loads((lock / "hashes.json").read_text(encoding="utf-8"))
    assert set(hashes) == set(thesis_launch.HASH_KEYS)
    assert all(len(value) == 64 for value in hashes.values())
    locked_document = (lock / "prereg.md").read_text(encoding="utf-8")
    assert prereg_hash(locked_document) == hashes["prereg_hash"]
    assert hashes["settings_sha256"] == thesis_launch.settings_sha256(SETTINGS_FILE)
    assert json.loads((lock / "plan.json").read_text(encoding="utf-8"))
    # The lock keeps the report of its check for the record, outside the document.
    locked_report = json.loads((lock / "readiness.json").read_text(encoding="utf-8"))
    assert locked_report["tier0_source"] == "engine_log" and "report_id" not in locked_report
    out = capsys.readouterr().out
    assert all(hashes[key] in out for key in thesis_launch.HASH_KEYS)

    checks_before = checker.calls
    launch = [*base, "launch", "--lock", str(lock), "--judge-key-file", _judge_key_file(tmp_path)]
    assert thesis_launch.run(launch, client=client) == 0
    assert checker.calls == checks_before + 1, "the launch makes its own readiness check"
    out = capsys.readouterr().out
    (token_file,) = lock.glob("*.host-token")
    run_id = token_file.name.removesuffix(".host-token")
    record = _run_record(client, run_id)
    assert record["kind"] == "full" and record["state"] == "created"
    assert record["config_hash"] == hashes["config_hash"] and record["prereg_stale"] is False
    # The server froze the locked document with the readiness report of the launch added.
    frozen = json.loads((lock / "frozen.json").read_text(encoding="utf-8"))
    assert frozen["locked_prereg_hash"] == hashes["prereg_hash"]
    assert record["prereg_hash"] == frozen["frozen_prereg_hash"] != hashes["prereg_hash"]
    assert _sha256(lock / "prereg.frozen.md") == frozen["frozen_prereg_hash"]
    assert frozen["frozen_prereg_hash"] in out
    readiness = client.get(f"/api/runs/{run_id}").json()["readiness"]
    assert readiness["at"] == frozen["readiness_at"] != locked_report["at"]
    stored = client.app.state.qr.store.find_run(run_id)  # type: ignore[attr-defined]
    assert stored.read_run().keys_present["anthropic"] is True
    # secrets stay out of the terminal; the host token is only in its file
    host_token = token_file.read_text(encoding="utf-8").strip()
    assert host_token and host_token not in out
    assert JUDGE_KEY not in out and PASSWORD not in out
    assert "Not started" in out


def test_launch_from_a_lock_stops_when_the_server_would_refuse_the_study(
    client: TestClient, tmp_path: Path
) -> None:
    """The engine was in order at the lock and is not at the launch, days later."""
    study = _thesis_study(tmp_path)
    lock = tmp_path / "registration"
    base = [*_files(tmp_path), "--study", str(study)]
    assert thesis_launch.run([*base, "lock", "--out", str(lock)], client=client) == 0
    _readiness(client).unavailable["qrng_aes"] = "route_test: the replies differ"
    launch = [*base, "launch", "--lock", str(lock), "--judge-key-file", _judge_key_file(tmp_path)]
    for force in ([], ["--force"]):
        with pytest.raises(SystemExit, match="arm 'qrng_aes' is not available: route_test"):
            thesis_launch.run([*launch, *force], client=client)
    assert list(lock.glob("*.host-token")) == [], "nothing was launched"
    assert client.app.state.qr.store.study_ids() == []  # type: ignore[attr-defined]


def test_launch_refuses_a_study_that_changed_after_the_lock(
    client: TestClient, tmp_path: Path
) -> None:
    study = _thesis_study(tmp_path)
    lock = tmp_path / "registration"
    base = [*_files(tmp_path), "--study", str(study)]
    thesis_launch.run([*base, "lock", "--out", str(lock)], client=client)
    launch = [*base, "launch", "--lock", str(lock), "--judge-key-file", _judge_key_file(tmp_path)]

    changed = yaml.safe_load(study.read_text(encoding="utf-8"))
    changed["seeds"] = [1, 7, 43]
    for arm in changed["arms"]:
        if arm.get("study_seed") == 42:
            arm["study_seed"] = 43
    study.write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="the study changed after it was locked"):
        thesis_launch.run(launch, client=client)

    # the study file restored, but the decision constants edited
    study.write_text(
        yaml.safe_dump(json.loads((lock / "config.json").read_text(encoding="utf-8"))),
        encoding="utf-8",
    )
    edited = tmp_path / "settings.json"
    settings = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    settings["tolerance"] = 0.02
    edited.write_text(json.dumps(settings), encoding="utf-8")
    other = [a if a != str(SETTINGS_FILE) else str(edited) for a in launch]
    with pytest.raises(SystemExit, match="settings_sha256"):
        thesis_launch.run(other, client=client)
    assert list(lock.glob("*.host-token")) == [], "nothing was launched"


def test_lock_refuses_a_template_with_placeholders(client: TestClient, tmp_path: Path) -> None:
    base = [*_files(tmp_path), "--study", str(TWO_PATHS)]
    with pytest.raises(SystemExit, match="template placeholders"):
        thesis_launch.run(
            [*base, "lock", "--out", str(tmp_path / "lock"), "--force"], client=client
        )


def test_the_pilot_switches_the_quantum_arms_off(client: TestClient, tmp_path: Path) -> None:
    study = _thesis_study(tmp_path)
    out = tmp_path / "pilot"
    args = [
        *_files(tmp_path), "--study", str(study),
        "pilot", "--out", str(out), "--judge-key-file", _judge_key_file(tmp_path),
    ]  # fmt: skip
    # Every arm the pilot runs must be ready: the server would run none of them otherwise,
    # and no option overrides that.
    checker = _readiness(client)
    checker.unavailable["ctrl_aes_a"] = "server_control: the control is not keyed by its seed"
    for force in ([], ["--force"]):
        with pytest.raises(SystemExit, match="arm 'ctrl_aes_a' is not available: server_control"):
            thesis_launch.run([*args, *force], client=client)
    assert list(out.glob("*.host-token")) == []
    # A quantum arm that is not ready does not concern the pilot: it is switched off.
    checker.unavailable.clear()
    checker.unavailable["qrng_aes"] = "the card is being serviced"
    assert thesis_launch.run(args, client=client) == 0
    (token_file,) = out.glob("*.host-token")
    record = _run_record(client, token_file.name.removesuffix(".host-token"))
    assert record["kind"] == "pilot"
    frozen = client.app.state.qr.store.load_study(record["study_id"])  # type: ignore[attr-defined]
    quantum = [arm for arm in frozen.arms if arm.source == "qrng"]
    assert quantum and all(arm.availability == "unavailable" for arm in quantum)
    assert any(arm.availability == "available" for arm in frozen.arms)


def test_the_smoke_file_launches_as_a_full_run_with_every_arm(
    client: TestClient, tmp_path: Path
) -> None:
    """The smoke rehearses the full study: both arms, a full run, a frozen pre-registration
    whose hash is the one the script sent."""
    out = tmp_path / "smoke"
    base = [*_files(tmp_path), "smoke"]  # no --study: the smoke file of the folder
    key = ["--judge-key-file", _judge_key_file(tmp_path), "--out", str(out)]
    # An eval that lacks something on the server stops the smoke test unless --force is given.
    checker = _readiness(client)
    checker.fields["prerequisites"] = [MISSING]
    with pytest.raises(SystemExit, match="aime2026 lacks dataset aime2026"):
        thesis_launch.run([*base, *key], client=client)
    assert thesis_launch.run([*base, *key, "--force"], client=client) == 0
    (token_file,) = out.glob("*.host-token")
    record = _run_record(client, token_file.name.removesuffix(".host-token"))
    assert record["kind"] == "full" and record["state"] == "created"
    assert record["prereg_stale"] is False
    frozen = client.app.state.qr.store.load_study(record["study_id"])  # type: ignore[attr-defined]
    assert [(arm.id, arm.source, arm.availability) for arm in frozen.arms] == [
        ("qrng_a", "qrng", "available"),
        ("ctrl_1", "prng_uniform", "available"),
    ]
    # It is the file as written: a designed study at a discard of 88 bits.
    assert frozen.design is not None and frozen.conditioning is not None
    assert frozen.conditioning.discard_bits == 88


def test_readiness_lines_name_the_servers_checks_and_arms_not_ready() -> None:
    report = {
        "tier0_source": "engine_log",
        "equivalence_ok": True,
        "determinism_tier": "bitwise",
        "arms": {"q": {"available": True}, "c": {"available": False, "reason": "route_test: x"}},
        "checks": [
            {"name": "route_test", "arm_id": "c", "ok": False, "detail": "replies differ"},
            {"name": "server_control", "arm_id": "c", "ok": True},
        ],
        "warnings": ["max_inflight 2 is below the 3 arms"],
    }
    lines = thesis_launch.describe_readiness(report)
    assert "  check route_test on c: FAILED: replies differ" in lines
    assert "  check server_control on c: passed" in lines
    assert "  warning: max_inflight 2 is below the 3 arms" in lines
    assert "  arm c: not ready (route_test: x)" in lines
    # An arm that is not ready is the server's to refuse (``blocking``); the script adds the
    # token log for a study the server would launch without it, and what an eval lacks.
    assert thesis_launch.readiness_problems(report, need_token_log=True) == []
    without_log = {**report, "tier0_source": "api_logprobs"}
    assert thesis_launch.readiness_problems(without_log, need_token_log=False) == []
    (problem,) = thesis_launch.readiness_problems(without_log, need_token_log=True)
    assert "engine token log is not available" in problem
    lacking = {**report, "prerequisites": [MISSING.model_dump(mode="json")]}
    (problem,) = thesis_launch.readiness_problems(lacking, need_token_log=True)
    assert problem.startswith("aime2026 lacks dataset aime2026 (the run would stop there)")


def test_the_thesis_template_is_not_a_smoke_test(client: TestClient, tmp_path: Path) -> None:
    study = str(STUDY_DIR / "study.yaml")
    args = [*_files(tmp_path), "--study", study, "smoke"]
    args += ["--judge-key-file", _judge_key_file(tmp_path)]
    with pytest.raises(SystemExit, match="not a smoke test"):
        thesis_launch.run(args, client=client)


def test_control_aborts_a_run_with_its_token_file(
    client: TestClient, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "smoke"
    launch = [*_files(tmp_path), "smoke", "--force", "--out", str(out),
              "--judge-key-file", _judge_key_file(tmp_path)]  # fmt: skip
    assert thesis_launch.run(launch, client=client) == 0
    (token_file,) = out.glob("*.host-token")
    run_id = token_file.name.removesuffix(".host-token")
    # The operator's script acts as an admin, whose abort needs no approval (test_approvals.py).
    accounts = client.app.state.qr.accounts  # type: ignore[attr-defined]
    user = accounts.find_user("alice")
    assert user is not None
    accounts.set_admin(user.user_id, True)
    control = ["--api", "http://testserver", "control", "--token-file", str(token_file), "abort"]
    assert thesis_launch.run(control, client=client) == 0
    assert f"{run_id}: abort -> aborted" in capsys.readouterr().out
    assert _run_record(client, run_id)["state"] == "aborted"


def test_a_wrong_password_is_reported_plainly(client: TestClient, tmp_path: Path) -> None:
    wrong = tmp_path / "wrong"
    wrong.write_text("not the password", encoding="utf-8")
    args = [
        "--api", "http://testserver", "--username", "alice", "--password-file", str(wrong),
        "lock", "--out", str(tmp_path / "lock"),
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="401"):
        thesis_launch.run(args, client=client)


# ── POST /config/parse (the wizard's "Load study file") ──────────────────────


def test_a_study_file_parses_into_a_full_configuration(client: TestClient) -> None:
    text = TWO_PATHS.read_text(encoding="utf-8")
    parsed = client.post("/api/config/parse", json={"text": text})
    assert parsed.status_code == 200, parsed.text
    body = parsed.json()
    assert body["unknown_cards"] == [] and len(body["config_hash"]) == 64
    config = body["config"]
    # defaults the file leaves out are present, which is what the wizard needs
    assert config["judge"]["provider"] == "anthropic" and config["judge"]["max_tokens"] == 1024
    assert all("overrides" in card for card in config["cards"])
    assert {arm["source"] for arm in config["arms"]} == {"qrng", "prng_uniform", "prng_resample"}
    assert config["conditioning"]["reference"] == "sliding"
    # the full form is itself a valid file and hashes the same
    again = client.post("/api/config/parse", json={"text": json.dumps(config)}).json()
    assert again["config_hash"] == body["config_hash"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("arms: [unclosed", "not valid YAML or JSON"),
        ("- just\n- a list\n", "does not hold a study configuration"),
        ("title: only a title\n", "not a valid study configuration"),
    ],
)
def test_a_bad_study_file_is_refused_with_the_reason(
    client: TestClient, text: str, message: str
) -> None:
    refused = client.post("/api/config/parse", json={"text": text})
    assert refused.status_code == 400
    assert message in refused.json()["error"]["message"]


def test_a_study_file_with_an_unknown_card_says_which(client: TestClient) -> None:
    config = yaml.safe_load((REPO_ROOT / "studies/study1.yaml").read_text(encoding="utf-8"))
    config["cards"] = [{"card_id": "creative_diversity"}, {"card_id": "no_such_eval"}]
    parsed = client.post("/api/config/parse", json={"text": yaml.safe_dump(config)})
    assert parsed.status_code == 200 and parsed.json()["unknown_cards"] == ["no_such_eval"]
