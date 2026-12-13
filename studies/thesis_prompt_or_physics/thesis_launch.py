#!/usr/bin/env python
"""Lock and launch the thesis study from a terminal.

The web app does every step of a study (the "Load study file" button on the
setup page, then readiness, the pre-registration, the launch and the run
page), and a researcher needs nothing else. This script is the operator's
tool: it does the same steps in a way that is easy to repeat and to check, and
keeps what was registered in one folder:

    # 1. readiness, then the pre-registration and its four hashes, saved to a folder
    python studies/thesis_prompt_or_physics/thesis_launch.py lock --out registration/

    # 2. the pilot: the control arms only (quantum arms switched off), needs no lock
    python studies/thesis_prompt_or_physics/thesis_launch.py pilot

    # 3. the full run: refuses unless the study still matches the locked hashes
    python studies/thesis_prompt_or_physics/thesis_launch.py launch --lock registration/ --start

    # the smoke test: smoke.yaml of this folder, both arms, as a full run
    python studies/thesis_prompt_or_physics/thesis_launch.py smoke --start

    # start, pause, resume or abort a run with the host token file a launch wrote
    python studies/thesis_prompt_or_physics/thesis_launch.py control --token-file <run_id>.host-token pause

``lock`` writes ``config.json``, ``readiness.json``, ``prereg.md``,
``plan.json`` and ``hashes.json`` (``config_hash``, ``plan_hash``,
``prereg_hash``, ``settings_sha256``). Those four hashes are what gets
registered; ``thesis_report.py register`` turns the folder into the text to
file. ``launch`` stops if the study file, the settings file or the registry
changed since the lock.

The readiness report and the two documents. A run starts under a readiness
report the server made itself, at most 30 minutes before the launch; the
server takes none from a request. A lock is made days before the full run, so
the locked ``prereg.md`` is rendered without a readiness report, and
``readiness.json`` is only the record of the check ``lock`` made. ``launch``
makes the check again and launches with that report, and the server freezes
the locked document with the report of the launch added. ``launch`` saves that
frozen document as ``prereg.frozen.md`` with its hash in ``frozen.json``. The
locked ``prereg_hash`` is therefore the hash of the document without its
readiness section, and the hash of the frozen document is the other one.

The arms are the study file's own. Which of them are quantum is read from each arm's
source (``qrng``, the one quantum source of ``cards/arm_roles.py``); the script names no
arm. Readiness prints the entropy server's checks of each arm (the route test among them).
What the server itself would refuse a launch for (an arm that is not available, arms that
do not share one pipeline, no engine token log for an arm that draws from the entropy
server, an entropy source that is not healthy) stops ``lock``, ``pilot``, ``smoke`` and
``launch``, and no option overrides it. ``--force`` overrides only what the script adds:
something an eval needs that is missing on the server.

Secrets are never arguments. The account password and the Anthropic judge key
are asked for at the prompt, or read from the files named by
``--password-file`` and ``--judge-key-file``. The run's host token, which is
needed to start, pause or abort it, is written to ``<run_id>.host-token`` in
the output folder with owner-only permissions and is not printed.

By default the script talks to https://evals-api.entropic.science; on the box
use ``--api http://127.0.0.1:8830``.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_API = "https://evals-api.entropic.science"
DEFAULT_STUDY = HERE / "study.yaml"
#: The one smoke file: every functional eval on one quantum arm and one control.
DEFAULT_SMOKE = HERE / "smoke.yaml"
DEFAULT_SETTINGS = HERE / "settings.json"
#: What a template still has to have replaced. The last one marks a part nobody has
#: confirmed yet (``models/schema.UNCONFIRMED_MARK``); the server refuses a launch for it.
PLACEHOLDERS = ("REPLACE_WITH_", "FILL-IN-BEFORE-REGISTRATION", "PIN_", "TO_BE_CONFIRMED")
HASH_KEYS = ("config_hash", "plan_hash", "prereg_hash", "settings_sha256")
#: The quantum source (``cards/arm_roles.py`` ``QUANTUM_SOURCE``); every other arm is a control.
QUANTUM_SOURCE = "qrng"


class LaunchError(SystemExit):
    """A refusal with a message for the operator (exit status 1)."""

    def __init__(self, message: str) -> None:
        super().__init__(f"error: {message}")


# ── inputs ───────────────────────────────────────────────────────────────────


def load_study(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise LaunchError(f"{path} is not a study file")
    return config


def placeholders_in(config: dict[str, Any]) -> list[str]:
    """Template placeholders still in the study (author, contact, settings hash, an open part)."""
    text = json.dumps(config)
    left = [marker for marker in PLACEHOLDERS if marker in text]
    # The raw arms' reference is registered only once both cards are characterised:
    # the window of a sliding reference and the fingerprint hashes it is scaled by.
    block = config.get("conditioning") or {}
    raw = any(arm.get("entropy") == "raw" for arm in config.get("arms", []))
    if raw and block.get("reference") in {"frozen", "sliding"}:
        if not block.get("fingerprints"):
            left.append("conditioning.fingerprints")
        if block.get("reference") == "sliding" and not block.get("window_draws"):
            left.append("conditioning.window_draws")
    return left


def settings_sha256(path: Path, config: dict[str, Any] | None = None) -> str:
    """The hash of the decision constants: those of the study's ``decision`` block when
    ``config`` has one (they are frozen with the study), else those of the settings file."""
    sys.path.insert(0, str(HERE))
    # the study's own module; not part of the package
    from thesis import load_settings, registered_settings

    try:
        registered = None if config is None else registered_settings(config)
    except ValueError as err:
        raise LaunchError(f"the study's decision block cannot be registered: {err}") from err
    return str((registered or load_settings(path)).sha256)


def quantum_arms(config: dict[str, Any]) -> list[str]:
    """Ids of the study's quantum arms, in the file's order."""
    return [arm["id"] for arm in config.get("arms", []) if arm.get("source") == QUANTUM_SOURCE]


def controls_only(config: dict[str, Any], reason: str) -> dict[str, Any]:
    """The study as a pilot run with every quantum arm switched off: no quantum number exists."""
    pilot = json.loads(json.dumps(config))
    for arm in pilot["arms"]:
        if arm.get("source") == QUANTUM_SOURCE:
            arm["availability"] = "unavailable"
            arm["unavailable_reason"] = reason
    pilot["pilot"] = {**(pilot.get("pilot") or {}), "enabled": True}
    # A design block registers a comparison of quantum arms with controls. With every
    # quantum arm switched off there is none, and the server refuses such a design: a
    # pilot on the controls registers nothing.
    pilot.pop("design", None)
    return pilot


def pilot_config(config: dict[str, Any]) -> dict[str, Any]:
    """The study with every quantum arm switched off: the pilot runs on the control arms only."""
    return controls_only(config, "pilot: control arms only (thesis runbook)")


def read_secret(file: Path | None, prompt: str) -> str:
    if file is not None:
        value = file.read_text(encoding="utf-8").strip()
    elif sys.stdin.isatty():
        value = getpass.getpass(prompt)
    else:
        raise LaunchError(
            f"no terminal to ask for it: {prompt.rstrip(': ')} needs a --…-file option"
        )
    if not value:
        raise LaunchError(f"empty value for: {prompt.rstrip(': ')}")
    return value


# ── the API ──────────────────────────────────────────────────────────────────


class Api:
    """The handful of calls the launch needs, on one signed-in session."""

    def __init__(self, client: httpx.Client, base: str) -> None:
        self.client = client
        self.base = base.rstrip("/") + ("" if base.rstrip("/").endswith("/api") else "/api")
        self.headers: dict[str, str] = {}

    def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.client.request(method, self.base + path, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                detail = response.text[:300]
            raise LaunchError(f"{method} {path} answered {response.status_code}: {detail}")
        return response.json()

    def login(self, username: str, password: str) -> None:
        data = self._send("POST", "/auth/login", json={"username": username, "password": password})
        self.headers = {"Authorization": f"Bearer {data['session_token']}"}

    def readiness(self, config: dict[str, Any]) -> dict[str, Any]:
        """The server's readiness check: ``{report_id, expires_at, report, blocking}``."""
        body = {"config": config, "throughput_probe": False}
        issued: dict[str, Any] = self._send("POST", "/readiness", json=body, headers=self.headers)
        return issued

    def prereg(self, config: dict[str, Any], readiness: dict[str, Any] | None) -> dict[str, Any]:
        body = {"config": config, "readiness": readiness}
        rendered: dict[str, Any] = self._send("POST", "/prereg/render", json=body)
        return rendered

    def frozen_prereg(self, study_id: str) -> str:
        """The pre-registration the server froze for the study."""
        response = self.client.get(f"{self.base}/studies/{study_id}/prereg.md")
        if response.status_code >= 400:
            raise LaunchError(f"GET /studies/{study_id}/prereg.md answered {response.status_code}")
        return response.text

    def launch(
        self,
        config: dict[str, Any],
        readiness_id: str,
        *,
        kind: str,
        prereg_hash: str | None,
        judge_key: str,
    ) -> dict[str, Any]:
        """Launch with the readiness report the server keeps under ``readiness_id``."""
        body: dict[str, Any] = {
            "config": config,
            "readiness_id": readiness_id,
            "kind": kind,
            "provider_keys": {"anthropic": judge_key},
        }
        if prereg_hash is not None:
            body["prereg_hash"] = prereg_hash
        launched: dict[str, Any] = self._send("POST", "/runs", json=body, headers=self.headers)
        return launched

    def start(self, run_id: str, host_token: str) -> dict[str, Any]:
        return self.control(run_id, host_token, "start")

    def control(self, run_id: str, host_token: str, action: str) -> dict[str, Any]:
        """Start, pause, resume or abort a run; the host token is all it needs."""
        answer: dict[str, Any] = self._send(
            "POST",
            f"/runs/{run_id}/control",
            json={"action": action},
            headers={"X-Host-Token": host_token},
        )
        return answer


# ── steps ────────────────────────────────────────────────────────────────────


def describe_readiness(report: dict[str, Any]) -> list[str]:
    """The readiness report in lines: token log, equivalence, each arm, the server checks."""
    arms = report.get("arms") or {}
    lines = [
        f"  token log: {report.get('tier0_source')}",
        f"  arms differ only in the entropy source: {report.get('equivalence_ok')}",
        f"  determinism: {report.get('determinism_tier')}",
    ]
    for arm_id, state in sorted(arms.items()):
        note = "" if state.get("available") else f" ({state.get('reason') or 'unavailable'})"
        lines.append(f"  arm {arm_id}: {'ready' if state.get('available') else 'not ready'}{note}")
    for piece in report.get("prerequisites") or []:
        if piece.get("needed_for") == "group_scores":
            lines.append(
                f"  note: {piece.get('card')} lacks {piece.get('kind')} {piece.get('name')}; its "
                "outcomes over several replies wait until it is on the server"
            )
    # The entropy server's checks: the controls are keyed, the route test, the raw reference,
    # the conditioning applied. A study without the block and without same-route controls
    # has none.
    for check in report.get("checks") or []:
        verdict = "passed" if check.get("ok") else "FAILED"
        detail = f": {check['detail']}" if check.get("detail") else ""
        lines.append(f"  check {check.get('name')} on {check.get('arm_id')}: {verdict}{detail}")
    for warning in report.get("warnings") or []:
        lines.append(f"  warning: {warning}")
    return lines


def readiness_problems(report: dict[str, Any], *, need_token_log: bool) -> list[str]:
    """What the script holds against a report beyond what the server refuses for.

    The server refuses a launch for an arm that is not ready, for arms that do not share
    one pipeline, and for a missing engine token log when an arm draws from the entropy
    server (``blocking`` of the readiness answer; :func:`check_ready` stops for those).
    This adds the token log for a study that has no such arm, because the sampler check
    and the first-word test read it, and what the selected evals lack on the server.
    """
    problems = []
    if need_token_log and report.get("tier0_source") != "engine_log":
        problems.append(
            "the engine token log is not available, so the sampler check (H0) and the "
            "first-word test (H4) could not be run"
        )
    # What the selected evals need on the server and it does not have (a dataset file, an
    # optional package, the sandbox). A run would stop at such an eval or store it unscored.
    # A piece that only the outcomes over several replies need is not in this list: the
    # run loses nothing without it, and `python -m qr_llm_evals.runner.groups <run_id>`
    # computes those outcomes once the piece is on the server (describe_readiness names it).
    for piece in report.get("prerequisites") or []:
        if piece.get("needed_for") == "group_scores":
            continue
        effect = "the run would stop there" if piece.get("needed_for") == "prompts" else "unscored"
        problems.append(
            f"{piece.get('card')} lacks {piece.get('kind', '').replace('_', ' ')} "
            f"{piece.get('name')} ({effect}): {piece.get('fix')}"
        )
    return problems


def check_ready(
    api: Api, config: dict[str, Any], *, need_token_log: bool, force: bool, what: str
) -> dict[str, Any]:
    """Make the readiness check, print it, and stop unless the study may be launched.

    Returns the server's answer (``report_id``, ``report``). What the server would refuse
    the launch for always stops; ``force`` overrides only the script's own findings.
    """
    issued = api.readiness(config)
    report: dict[str, Any] = issued["report"]
    print("\n".join(describe_readiness(report)))
    refused = issued.get("blocking") or []
    if refused:
        raise LaunchError(f"not ready to {what}; the server would refuse: " + "; ".join(refused))
    problems = readiness_problems(report, need_token_log=need_token_log)
    if problems and not force:
        raise LaunchError(f"not ready to {what}: " + "; ".join(problems) + " (--force overrides)")
    return issued


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def save_host_token(out: Path, launched: dict[str, Any]) -> Path:
    path = out / f"{launched['run_id']}.host-token"
    path.write_text(launched["host_token"] + "\n", encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)
    return path


def cmd_lock(api: Api, args: argparse.Namespace) -> int:
    config = load_study(args.study)
    left = placeholders_in(config)
    if left and not args.allow_placeholders:
        raise LaunchError(
            f"{args.study.name} still has template placeholders ({', '.join(left)}); fill in the "
            "author, the contact, the settings hash and the raw reference, and confirm what is "
            "marked as to be confirmed, first (runbook)"
        )
    settings_hash = settings_sha256(args.settings, config)
    # A study with a decision block holds its constants; one without names their hash.
    in_study = config.get("decision") is not None
    if not in_study and settings_hash not in json.dumps(config) and not args.allow_placeholders:
        raise LaunchError(
            f"the settings hash {settings_hash} is not written into the study's expectations; "
            "the decision constants would not be part of the registration (runbook, step 3)"
        )
    print("Checking readiness…")
    issued = check_ready(api, config, need_token_log=True, force=args.force, what="lock")

    # Without the report: the lock outlives it, and the launch brings its own.
    rendered = api.prereg(config, None)
    hashes = {
        "config_hash": rendered["config_hash"],
        "plan_hash": rendered["plan_hash"],
        "prereg_hash": rendered["prereg_hash"],
        "settings_sha256": settings_hash,
    }
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "readiness.json", issued["report"])
    write_json(out / "plan.json", rendered["plan"])
    write_json(out / "hashes.json", hashes)
    (out / "prereg.md").write_text(rendered["markdown"], encoding="utf-8", newline="\n")
    print(f"\nLocked in {out}:")
    for key in HASH_KEYS:
        print(f"  {key}: {hashes[key]}")
    print("\nRegister these four hashes before the full run (runbook, step 6).")
    return 0


def cmd_pilot(api: Api, args: argparse.Namespace) -> int:
    config = pilot_config(load_study(args.study))
    print("Checking readiness for the pilot (quantum arms switched off)…")
    issued = check_ready(api, config, need_token_log=False, force=args.force, what="launch")
    judge_key = read_secret(args.judge_key_file, "Anthropic judge key: ")
    launched = api.launch(
        config, issued["report_id"], kind="pilot", prereg_hash=None, judge_key=judge_key
    )
    return _after_launch(api, args, launched, args.out)


def cmd_smoke(api: Api, args: argparse.Namespace) -> int:
    """The smoke test: the smoke file, launched as the web app launches a study.

    Every arm of the file runs, the quantum arm included, and the run is a full run under
    a frozen pre-registration: the smoke rehearses the full study, so it is launched the
    way the full study is. The hash sent with the launch is that of the document rendered
    with the readiness report of this launch, as the web app sends it. The thesis template
    itself is refused: its smoke file is ``smoke.yaml``, the default of this command.
    """
    if args.study.resolve() == DEFAULT_STUDY.resolve():
        raise LaunchError(
            "the thesis study itself is not a smoke test; its smoke file is "
            f"{DEFAULT_SMOKE.name} in the same folder, the default of this command"
        )
    config = load_study(args.study)
    print("Checking readiness for the smoke test…")
    issued = check_ready(api, config, need_token_log=True, force=args.force, what="launch")
    judge_key = read_secret(args.judge_key_file, "Anthropic judge key: ")
    rendered = api.prereg(config, issued["report"])
    launched = api.launch(
        config,
        issued["report_id"],
        kind="full",
        prereg_hash=rendered["prereg_hash"],
        judge_key=judge_key,
    )
    return _after_launch(api, args, launched, args.out)


def cmd_control(api: Api, args: argparse.Namespace) -> int:
    """Start, pause, resume or abort a run with the host token file its launch wrote."""
    token_file: Path = args.token_file
    run_id = args.run_id or token_file.name.removesuffix(".host-token")
    token = token_file.read_text(encoding="utf-8").strip()
    answer = api.control(run_id, token, args.action)
    print(f"{run_id}: {args.action} -> {answer.get('state', '?')}")
    return 0


def cmd_launch(api: Api, args: argparse.Namespace) -> int:
    lock: Path = args.lock
    try:
        locked = json.loads((lock / "hashes.json").read_text(encoding="utf-8"))
        config = json.loads((lock / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise LaunchError(f"{lock} is not a lock folder ({err.filename} is missing)") from err

    current = load_study(args.study)
    if current != config:
        raise LaunchError(
            f"{args.study} differs from the locked {lock / 'config.json'}: the study changed "
            "after it was locked. Lock (and register) again, or restore the study file."
        )
    # The locked document was rendered without a readiness report, so this one is too.
    now = {
        **api.prereg(config, None),
        "settings_sha256": settings_sha256(args.settings, config),
    }
    changed = [key for key in HASH_KEYS if now[key] != locked.get(key)]
    if changed:
        detail = "; ".join(f"{key} is {now[key]}, locked {locked.get(key)}" for key in changed)
        raise LaunchError(
            "the study no longer matches what was locked (the settings file, the eval registry "
            f"or the server's pre-registration template changed): {detail}"
        )
    print("The study matches the locked hashes:")
    for key in HASH_KEYS:
        print(f"  {key}: {locked[key]}")

    # The run starts under a readiness report made now; the one of the lock is too old.
    print("\nChecking readiness for the full run…")
    issued = check_ready(api, config, need_token_log=True, force=args.force, what="launch")
    judge_key = read_secret(args.judge_key_file, "Anthropic judge key: ")
    launched = api.launch(
        config,
        issued["report_id"],
        kind="full",
        prereg_hash=locked["prereg_hash"],
        judge_key=judge_key,
    )
    if launched.get("prereg_stale"):
        # The run exists but was not started; say so loudly and leave it idle.
        token_file = save_host_token(lock, launched)
        raise LaunchError(
            f"run {launched['run_id']} was created but the server froze a pre-registration "
            f"of another study than the locked one. It was NOT started. Abort it from the web "
            f"page (host token in {token_file}) and find out what changed."
        )
    # What the server froze: the locked document with the readiness report of this launch.
    frozen = api.frozen_prereg(launched["study_id"])
    (lock / "prereg.frozen.md").write_bytes(frozen.encode("utf-8"))
    frozen_hash = hashlib.sha256(frozen.encode("utf-8")).hexdigest()
    write_json(
        lock / "frozen.json",
        {
            "study_id": launched["study_id"],
            "run_id": launched["run_id"],
            "frozen_prereg_hash": frozen_hash,
            "locked_prereg_hash": locked["prereg_hash"],
            "readiness_at": issued["report"].get("at"),
        },
    )
    print("The server froze the locked document with this launch's readiness report added.")
    print(f"  SHA-256 of the frozen document ({lock / 'prereg.frozen.md'}) is {frozen_hash}")
    return _after_launch(api, args, launched, lock)


def _after_launch(api: Api, args: argparse.Namespace, launched: dict[str, Any], out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    token_file = save_host_token(out, launched)
    print(f"\nRun {launched['run_id']} created in study {launched['study_id']}.")
    print(f"Host token saved to {token_file} (needed to start, pause or abort the run).")
    if args.start:
        state = api.start(launched["run_id"], launched["host_token"])
        print(f"Started: {state.get('state', 'running')}.")
    else:
        print("Not started. Start it from the run page, or run this command again with --start.")
    return 0


# ── command line ─────────────────────────────────────────────────────────────


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    top.add_argument("--api", default=DEFAULT_API, help=f"API origin (default {DEFAULT_API})")
    top.add_argument(
        "--study",
        type=Path,
        help=f"study file (YAML); default {DEFAULT_STUDY.name}, and {DEFAULT_SMOKE.name} for 'smoke'",
    )
    top.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS, help="thesis settings file")
    top.add_argument("--username", help="account name (asked for when omitted)")
    top.add_argument("--password-file", type=Path, help="file holding the account password")
    sub = top.add_subparsers(dest="command", required=True)

    lock = sub.add_parser("lock", help="readiness, pre-registration and the four hashes")
    lock.add_argument("--out", type=Path, required=True, help="folder to write the lock into")
    lock.add_argument(
        "--force",
        action="store_true",
        help="lock although an eval lacks something on the server",
    )
    lock.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="lock a template that still has placeholders (rehearsals only)",
    )

    pilot = sub.add_parser("pilot", help="launch the pilot with the quantum arms switched off")
    smoke = sub.add_parser("smoke", help="launch the smoke file as a full run, every arm")
    launch = sub.add_parser("launch", help="launch the full run from a lock folder")
    launch.add_argument("--lock", type=Path, required=True, help="folder written by 'lock'")
    for command in (pilot, smoke, launch):
        command.add_argument("--judge-key-file", type=Path, help="file holding the Anthropic key")
        command.add_argument("--start", action="store_true", help="start generation right away")
    for command in (pilot, smoke):
        command.add_argument(
            "--out", type=Path, default=Path("."), help="folder for the host token file"
        )
    for command in (pilot, smoke, launch):
        command.add_argument(
            "--force",
            action="store_true",
            help="launch although an eval lacks something on the server",
        )

    control = sub.add_parser("control", help="start, pause, resume or abort a run")
    control.add_argument(
        "--token-file", type=Path, required=True, help="the <run_id>.host-token a launch wrote"
    )
    control.add_argument("--run-id", help="default: read from the token file's name")
    control.add_argument("action", choices=["start", "pause", "resume", "abort"])
    return top


def run(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    args = parser().parse_args(argv)
    if args.study is None:
        args.study = DEFAULT_SMOKE if args.command == "smoke" else DEFAULT_STUDY
    own = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(600, connect=15))
    try:
        api = Api(http, args.api)
        if args.command == "control":  # the host token is the credential; no login
            return cmd_control(api, args)
        username = args.username or (input("Account name: ") if sys.stdin.isatty() else "")
        if not username:
            raise LaunchError("give the account name with --username")
        api.login(username, read_secret(args.password_file, "Account password: "))
        commands = {"lock": cmd_lock, "pilot": cmd_pilot, "smoke": cmd_smoke, "launch": cmd_launch}
        return commands[args.command](api, args)
    finally:
        if own:
            http.close()


if __name__ == "__main__":
    raise SystemExit(run())
