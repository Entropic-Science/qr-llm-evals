"""``python -m qr_llm_evals.preflight`` — rehearse the boot without binding a socket.

Run it under the unit's environment before ``systemctl restart qr-llm-evals``::

    sudo systemd-run --quiet --wait --pipe --collect -p User=qr-llm-evals \\
        -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \\
        /opt/qr-llm-evals/.venv/bin/python -m qr_llm_evals.preflight

Checks (each prints one plain line):

``config``      the environment parses (``config.load_settings``).
``data_dir``    ``QR_EVALS_DATA_DIR`` exists (or can be created) and is writable.
``keys``        ``file`` mode: the keys file is readable and parses, with ≥ 1
                entry; ``probe`` mode: the edge origin answers.
``engine``      the shared vLLM answers ``GET /health`` (non-fatal: the API
                still serves the registry while the engine restarts; runs
                will fail readiness instead).
``registry``    ``evals/*.yaml`` and ``config/*.yaml`` load.
``mail``        only when ``QR_EVALS_MAIL_ENABLED`` is on: this user can read
                ``QR_EVALS_SMTP_PASSWORD_FILE`` and the file is not readable by
                everyone. Its mode is looked at, never its content (invariant 3).
                Fatal: a watchdog whose mail can never be sent tells nobody.

With ``--cards`` it also prints, one line per missing piece, what each eval of
the registry needs on this machine and does not find: a dataset file of the
asset store, an optional package, the sandbox service
(``readiness/prerequisites.py``). Those lines are warnings: they never change
the exit code, because the service runs every other eval without them.

Exit ``0`` when everything passes, ``1`` when only non-fatal checks failed,
``2`` when a fatal check failed (the same refusal the service would log).
The entrypoint reuses :func:`run_checks` so the two can never disagree.

``--warnings-ok`` turns exit ``1`` into ``0``. The unit starts with it: after a
reboot the engine may need minutes to load, and the API serves the registry
meanwhile. A deploy runs the checks without it and refuses on a warning.

``--runs`` makes no check. It lists the runs the backend is working on
(:data:`WORKING_STATES`), which a restart would interrupt, and prints one
line on standard output: ``qr-llm-evals runs: none``, or the count. Exit
``0`` for none and ``3`` otherwise. ``scripts/deploy.sh`` and
``scripts/rollback.sh`` ask it before they restart the service.

``--checks`` makes no check either. Asked of the release about to be
activated, it lists the unfinished runs of a study with a design or a
conditioning block that started under another version of the result checks:
this release would refuse to resume them (``Orchestrator.start_refusals``).
It prints ``qr-llm-evals checks: none``, or the count, and exits ``0`` or
``4``. The deploy refuses on ``4`` unless the operator says
``--allow-checks-change``.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx

from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.loader import CardLoadError, load_cards
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.keys.verify import FileKeyVerifier, KeyVerifyUnavailable
from qr_llm_evals.models.catalogue import CatalogueError, load_catalogue
from qr_llm_evals.models.providers import ProviderProfileError, load_provider_profiles
from qr_llm_evals.readiness.prerequisites import by_card, missing_prerequisites
from qr_llm_evals.store.paths import DataRoot

EXIT_OK = 0
EXIT_WARN = 1
EXIT_REFUSED = 2
EXIT_WORKING = 3
EXIT_CHECKS_CHANGE = 4
ENGINE_TIMEOUT_S = 3.0
#: The states in which a thread of the backend works on a run. A restart interrupts it:
#: replies in flight are cut, and the keys the run was given are gone with the process.
WORKING_STATES: frozenset[str] = frozenset({"running", "analysing"})
#: The line of ``--runs`` that says nothing would be interrupted. The deploy scripts look
#: for it, so that a release from before ``--runs`` is not taken for "no run".
NO_RUNS_LINE = "qr-llm-evals runs: none"
#: The line of ``--checks`` that says no run would be held up by this release's checks.
NO_CHECKS_LINE = "qr-llm-evals checks: none"
#: States of a run that is over: its checks version no longer matters.
ENDED_STATES: frozenset[str] = frozenset({"complete", "aborted"})


class BootRefused(Exception):
    """The environment cannot start the service (the message names why)."""


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str
    fatal: bool = True

    @property
    def line(self) -> str:
        mark = "OK " if self.ok else ("FAIL" if self.fatal else "WARN")
        return f"[{mark}] {self.name}: {self.detail}"


def check_data_dir(settings: Settings) -> Check:
    root = Path(settings.data_dir)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, prefix=".preflight-", delete=True):
            pass
    except OSError as err:
        return Check("data_dir", False, f"{root} is not writable: {err}")
    return Check("data_dir", True, f"{root} writable")


def check_keys(settings: Settings) -> Check:
    if settings.key_verify == "probe":
        try:
            with httpx.Client(timeout=ENGINE_TIMEOUT_S) as client:
                resp = client.get(settings.edge_origin + "/health")
        except httpx.HTTPError as err:
            return Check(
                "keys", False, f"edge {settings.edge_origin} unreachable: {type(err).__name__}"
            )
        return Check(
            "keys", True, f"probe mode; edge {settings.edge_origin} answered {resp.status_code}"
        )
    path = Path(settings.keys_file)
    if not path.exists():
        return Check("keys", False, f"{path} not found (QR_EVALS_KEYS_FILE)")
    if not os.access(path, os.R_OK):
        return Check(
            "keys",
            False,
            f"{path} is not readable by this user "
            "(chgrp qr-llm-evals + chmod 0640 on the qr-llm-api side; docs/SETUP_GUIDE.md)",
        )
    try:
        count = FileKeyVerifier(path).reload()
    except KeyVerifyUnavailable as err:
        return Check("keys", False, str(err))
    if count == 0:
        return Check("keys", False, f"{path} has no key entries; nobody could launch a run")
    return Check("keys", True, f"{path}: {count} entr{'y' if count == 1 else 'ies'}")


def check_engine(settings: Settings) -> Check:
    url = settings.vllm_origin + "/health"
    try:
        with httpx.Client(timeout=ENGINE_TIMEOUT_S) as client:
            resp = client.get(url)
    except httpx.HTTPError as err:
        return Check("engine", False, f"{url} unreachable: {type(err).__name__}", fatal=False)
    ok = resp.status_code < 400
    return Check("engine", ok, f"{url} answered {resp.status_code}", fatal=False)


#: How the folder and the file are set on the box, for the sentence of a refusal.
MAIL_FOLDER_FIX = (
    "sudo install -d -o root -g qr-llm-evals -m 0710 /etc/qr-llm-evals; "
    "sudo chown root:qr-llm-evals {path} && sudo chmod 0640 {path}"
)


def check_mail(settings: Settings) -> Check | None:
    """With mail on: the relay password's file can be read here and by nobody else.

    ``None`` when mail is off. Asks the file system for the mode only; the
    password is never read (``notify.mail`` reads it at each send).
    """
    if not settings.mail_enabled or settings.smtp_password_file is None:
        return None
    return _secret_file("mail", Path(settings.smtp_password_file))


def check_key_file(settings: Settings) -> Check | None:
    """With saved keys on: the server key's file is set like the mail password's.

    ``None`` when ``QR_EVALS_KEY_ENCRYPTION_FILE`` is unset. The key is never
    read here (``accounts.saved_keys`` reads it at each use).
    """
    if settings.key_encryption_file is None:
        return None
    return _secret_file("saved keys", Path(settings.key_encryption_file))


def _secret_file(name: str, path: Path) -> Check:
    """A secret's file can be read here and by nobody else; its mode only is asked."""
    fix = MAIL_FOLDER_FIX.format(path=path)
    try:
        mode = path.stat().st_mode
    except OSError as err:
        return Check(
            name,
            False,
            f"{path} cannot be reached by this user ({type(err).__name__}): its folder must be "
            f"0710 root:qr-llm-evals so the service passes through it; {fix}",
        )
    if not os.access(path, os.R_OK):
        return Check(name, False, f"{path} is not readable by this user; {fix}")
    if mode & stat.S_IROTH:
        return Check(
            name,
            False,
            f"{path} is readable by everyone (mode {stat.S_IMODE(mode):04o}); {fix}",
        )
    return Check(name, True, f"{path} readable here and not by everyone")


def check_registry() -> Check:
    try:
        cards = load_cards()
        catalogue = load_catalogue()
        providers = load_provider_profiles()
    except (CardLoadError, CatalogueError, ProviderProfileError, OSError, ValueError) as err:
        return Check("registry", False, f"{type(err).__name__}: {err}")
    return Check(
        "registry",
        True,
        f"{len(cards)} cards, {len(catalogue.entries)} models, {len(providers)} provider profiles",
    )


def card_lines(settings: Settings) -> list[str]:
    """One warning line per piece an eval needs and this machine lacks, then a count."""
    try:
        cards = load_cards()
    except (CardLoadError, OSError, ValueError):
        return []  # the registry check has already said so
    missing = missing_prerequisites(sorted(cards), root=Path(settings.assets_dir))
    lacking = by_card(missing)
    lines = [f"[WARN] cards: {piece.line}" for piece in missing]
    lines.append(
        f"[{'WARN' if lacking else 'OK '}] cards: {len(cards) - len(lacking)} of {len(cards)} "
        "evals have everything they need on this machine"
    )
    return lines


@dataclass(frozen=True, slots=True)
class WorkingRun:
    study_id: str
    run_id: str
    state: str

    @property
    def line(self) -> str:
        return f"[RUN ] {self.state}: {self.run_id} (study {self.study_id})"


def working_runs(settings: Settings) -> list[WorkingRun]:
    """The runs a restart of the backend would interrupt, read from every ``run.json``.

    The files are read as plain JSON and only for their state, so the release
    that is about to be activated can read what another release wrote. A
    record that cannot be read is not counted: it is written by rename, so
    it is never half there while a run is going on.
    """
    root = DataRoot(Path(settings.data_dir))
    found: list[WorkingRun] = []
    for study_id in root.study_ids():
        study = root.study(study_id)
        for run_id in study.run_ids():
            try:
                record = json.loads(study.run(run_id).run_json.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            state = record.get("state") if isinstance(record, dict) else None
            if state in WORKING_STATES:
                found.append(WorkingRun(study_id, run_id, str(state)))
    return found


def checks_changed_runs(settings: Settings) -> list[WorkingRun]:
    """Unfinished runs of a designed or conditioned study recorded under other result checks.

    Read as plain JSON, like :func:`working_runs`: ``checks_version`` from
    ``run.json`` and the study's blocks from ``study.json``.
    """
    root = DataRoot(Path(settings.data_dir))
    found: list[WorkingRun] = []
    for study_id in root.study_ids():
        study = root.study(study_id)
        try:
            meta = json.loads(study.study_json.read_text(encoding="utf-8"))
            config = meta.get("config") or {}
        except (OSError, ValueError, AttributeError):
            continue
        if config.get("design") is None and config.get("conditioning") is None:
            continue
        for run_id in study.run_ids():
            try:
                record = json.loads(study.run(run_id).run_json.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            version = record.get("checks_version") if isinstance(record, dict) else None
            state = str(record.get("state")) if isinstance(record, dict) else ""
            if version is not None and version != rc.CHECKS_VERSION and state not in ENDED_STATES:
                found.append(WorkingRun(study_id, run_id, f"{state} under checks {version}"))
    return found


def report_checks(settings: Settings) -> int:
    """Print what ``--checks`` promises and return its exit code."""
    runs = checks_changed_runs(settings)
    for run in runs:
        print(run.line, file=sys.stderr)
    print(
        f"qr-llm-evals checks: {len(runs)} would not resume under version {rc.CHECKS_VERSION}"
        if runs
        else NO_CHECKS_LINE
    )
    return EXIT_CHECKS_CHANGE if runs else EXIT_OK


def report_runs(settings: Settings) -> int:
    """Print what ``--runs`` promises and return its exit code."""
    runs = working_runs(settings)
    for run in runs:
        print(run.line, file=sys.stderr)
    print(f"qr-llm-evals runs: {len(runs)} being worked on" if runs else NO_RUNS_LINE)
    return EXIT_WORKING if runs else EXIT_OK


def run_checks(settings: Settings, *, engine: bool = True) -> Iterator[Check]:
    yield check_data_dir(settings)
    yield check_keys(settings)
    yield check_registry()
    mail = check_mail(settings)
    if mail is not None:
        yield mail
    key_file = check_key_file(settings)
    if key_file is not None:
        yield key_file
    if engine:
        yield check_engine(settings)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    quiet = "--quiet" in args
    try:
        settings = load_settings()
    except SystemExit as err:
        print(f"[FAIL] config: {err}", file=sys.stderr)
        return EXIT_REFUSED
    if "--runs" in args:
        return report_runs(settings)
    if "--checks" in args:
        return report_checks(settings)
    if not quiet:
        print(
            f"[OK ] config: bind {settings.bind_host}:{settings.bind_port}, "
            f"engine {settings.vllm_origin}, key_verify={settings.key_verify}, "
            f"data_dir={settings.data_dir}",
            file=sys.stderr,
        )
    worst = EXIT_OK
    for check in run_checks(settings):
        if not quiet or not check.ok:
            print(check.line, file=sys.stderr)
        if not check.ok:
            worst = max(worst, EXIT_REFUSED if check.fatal else EXIT_WARN)
    if "--cards" in args:
        for line in card_lines(settings):
            if not quiet or line.startswith("[WARN]"):
                print(line, file=sys.stderr)
    verdict = {EXIT_OK: "OK", EXIT_WARN: "OK with warnings", EXIT_REFUSED: "REFUSED"}[worst]
    print(f"qr-llm-evals preflight: {verdict}", file=sys.stderr)
    if worst == EXIT_WARN and "--warnings-ok" in args:
        return EXIT_OK
    return worst


if __name__ == "__main__":  # pragma: no cover - process entry
    raise SystemExit(main())


__all__ = [
    "EXIT_OK",
    "EXIT_REFUSED",
    "EXIT_WARN",
    "EXIT_CHECKS_CHANGE",
    "EXIT_WORKING",
    "NO_RUNS_LINE",
    "NO_CHECKS_LINE",
    "WORKING_STATES",
    "BootRefused",
    "Check",
    "WorkingRun",
    "check_data_dir",
    "check_engine",
    "check_keys",
    "check_key_file",
    "check_mail",
    "card_lines",
    "check_registry",
    "main",
    "report_runs",
    "run_checks",
    "working_runs",
]
