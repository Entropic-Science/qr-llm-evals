#!/usr/bin/env python
"""The scripted rehearsal: what a researcher does in the web app, on the stub engine.

One command, run again after any change::

    python scripts/rehearsal/rehearse.py [--study FILE] [--keep]

It starts the rehearsal backend (``server.py``: the production app on the stub engine, an
empty data folder under the system's temporary folder, a port of its own) and the web app's
dev server pointed at it, signs up an admin and a researcher who is not an admin, and drives
a browser through the researcher's steps with the ``agent-browser`` CLI (the browser tool of
the operator's machine; nothing is added to the repository's dependencies). The admin acts in
a second browser session. Each step checks what the page shows. The first failed check stops
the rehearsal with exit code 1 and a screenshot; every process the script started is stopped
whatever happens. ``--keep`` leaves the work folder for a look afterwards.

The asset store is ``QR_EVALS_ASSETS_DIR`` (``python -m qr_llm_evals.assets --root DIR fetch``
fills one); the evals that need a checkpoint report it in readiness and are still walked.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import yaml
import zstandard

ROOT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from server import ADMIN_KEY, USER_KEY  # noqa: E402

PASSWORD = "rehearsal-password-0123"
ADMIN, USER = "rehearsal_admin", "rehearsal_user"
DEFAULT_STUDY = ROOT / "studies" / "thesis_prompt_or_physics" / "smoke_tenth.yaml"


class Failed(Exception):
    """A check of the rehearsal failed: the message says which and what the page showed."""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for(what: str, check: Callable[[], bool], timeout: float, every: float = 1.0) -> None:
    """A bounded poll with a message: a rehearsal never waits on the clock alone."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if check():
                return
        except (httpx.HTTPError, subprocess.SubprocessError, Failed):
            pass
        time.sleep(every)
    raise Failed(f"timed out after {timeout:.0f} s waiting for {what}")


class Browser:
    """One ``agent-browser`` session: a browser context of its own (cookies, tabs)."""

    def __init__(self, session: str, shots: Path) -> None:
        self.session, self.shots = session, shots

    def run(self, *args: str, timeout: float = 120) -> str:
        exe = shutil.which("agent-browser")
        if exe is None:
            raise Failed("agent-browser is not installed (npm install -g agent-browser)")
        # Output to a file, never a pipe: the first command of a session starts the CLI's
        # daemon, which inherits the handles and would keep a pipe open until it exits.
        with tempfile.TemporaryFile() as out:
            done = subprocess.run(
                [exe, "--session", self.session, *args],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            out.seek(0)
            text = out.read().decode("utf-8", errors="replace")
        if done.returncode != 0:
            raise Failed(f"agent-browser {' '.join(args[:3])}: {text.strip()}")
        return text

    def open(self, url: str) -> None:
        self.run("open", url)

    def text(self) -> str:
        return self.run("get", "text", "body")

    def see(self, *phrases: str, timeout: float = 30) -> str:
        """Wait until the page shows every phrase; fail with what it shows otherwise."""
        seen = ""

        def shows() -> bool:
            nonlocal seen
            seen = self.text()
            return all(phrase in seen for phrase in phrases)

        try:
            wait_for(f"the page to show {phrases!r}", shows, timeout)
        except Failed as err:
            missing = [p for p in phrases if p not in seen]
            raise Failed(f"{err}; missing {missing!r}; the page shows: {seen[:1500]}") from None
        return seen

    def click(self, role: str, name: str) -> None:
        self.run("find", "role", role, "click", "--name", name)

    def fill(self, label: str, value: str) -> None:
        self.run("find", "label", label, "fill", value)

    def upload(self, selector: str, path: Path) -> None:
        self.run("upload", selector, str(path))

    def screenshot(self, name: str) -> Path:
        path = self.shots / f"{self.session}-{name}.png"
        with contextlib.suppress(Failed, subprocess.SubprocessError):
            self.run("screenshot", str(path))
        return path

    def close(self) -> None:
        with contextlib.suppress(Failed, subprocess.SubprocessError):
            self.run("close", timeout=30)


class Stack:
    """The backend and the web app's dev server, started and stopped together."""

    def __init__(self, work: Path, assets: Path) -> None:
        self.work, self.assets = work, assets
        self.api_port, self.web_port = free_port(), free_port()
        self.procs: list[subprocess.Popen[bytes]] = []

    @property
    def web(self) -> str:
        return f"http://127.0.0.1:{self.web_port}"

    @property
    def api(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def start(self) -> None:
        env = {**os.environ, "PYTHONUTF8": "1", "QR_EVALS_ASSETS_DIR": str(self.assets)}
        logs = self.work / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self.procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("server.py")),
                    str(self.work / "server"),
                    str(self.assets),
                    str(self.api_port),
                    self.web,
                ],
                env=env,
                stdout=(logs / "server.log").open("wb"),
                stderr=subprocess.STDOUT,
            )
        )
        pnpm = shutil.which("pnpm")
        if pnpm is None:
            raise Failed("pnpm is not installed")
        self.procs.append(
            subprocess.Popen(
                [pnpm, "exec", "vite", "--port", str(self.web_port), "--strictPort"]
                + ["--host", "127.0.0.1"],
                cwd=ROOT / "apps" / "web",
                env={**env, "VITE_API_BASE": self.api},
                stdout=(logs / "web.log").open("wb"),
                stderr=subprocess.STDOUT,
            )
        )
        wait_for("the backend", lambda: httpx.get(f"{self.api}/api/health").status_code == 200, 120)
        wait_for("the web app", lambda: httpx.get(self.web).status_code == 200, 120)

    def make_admin(self, username: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "qr_llm_evals.accounts.cli"]
            + ["--db", str(self.work / "server" / "data" / "accounts.sqlite")]
            + ["make-admin", username],
            check=True,
            capture_output=True,
            env={**os.environ, "PYTHONUTF8": "1"},
        )

    def engine(self, *, fail: bool) -> None:
        httpx.post(f"{self.api}/rehearsal/engine", json={"fail": fail}).raise_for_status()

    def run_view(self, run_id: str) -> dict[str, Any]:
        return httpx.get(f"{self.api}/api/runs/{run_id}").json()

    def stop(self) -> None:
        for proc in reversed(self.procs):
            if proc.poll() is None:
                # The dev server starts children of its own; take the whole tree.
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True
                    )
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()


# ── the walk ────────────────────────────────────────────────────────────────


def sign_up(browser: Browser, stack: Stack, username: str, key: str) -> None:
    browser.open(f"{stack.web}/signup")
    # The sign-in form has the same labels: fill only once the sign-up form is there.
    browser.see("An account links one api.entropic.science key to a username")
    browser.fill("Username", username)
    browser.fill("Password", PASSWORD)
    browser.fill("api.entropic.science key", key)
    browser.click("button", "Create account")
    browser.see(username)


def step(name: str) -> None:
    print(f"-- {name}", flush=True)


def sign_ups(stack: Stack, user: Browser, admin: Browser) -> None:
    step("sign up the admin and the researcher")
    sign_up(admin, stack, ADMIN, ADMIN_KEY)
    stack.make_admin(ADMIN)
    sign_up(user, stack, USER, USER_KEY)
    print("PASS accounts", flush=True)


#: The evals of the rehearsal's own study, cut at runtime from ``smoke_tenth.yaml`` (never a file
#: written by hand): the two token-stream hypotheses and the probe (the design block), what the
#: thesis decision module reads (opinion, the guessers), a judged eval and one with an outcome over
#: several replies. The whole smoke on the stub engine stops on 18 evals whose scorer cannot read
#: the stub's words, each stop needing an admin; these few still show every phase.
SMALL_EVALS = (
    "tier0_pit_residuals",
    "tier0_mmd_hamming",
    "self_referential_probe",
    "opinion_quantum_sampling",
    "guesser_warmup_replies",
    "guesser_warmup",
    "source_guessing_self_report",
    "darkbench",
    "ifbench",
)
JUDGE_KEY = "sk-ant-rehearsal-stub-judge"


def derived_studies(source: Path, work: Path) -> dict[str, Path]:
    """The rehearsal's three studies, written from ``source`` into the work folder.

    ``small``: :data:`SMALL_EVALS` with the design and decision blocks. ``tiny``: one judged eval
    at its first prompts, no design, for the abort and the withdrawal. ``big``: every eval of the
    full smoke on all its prompts, above the free size, for the start an admin must approve.
    """
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    small = {**config, "title": "Rehearsal: the smoke's phases on the stub engine"}
    small["cards"] = [c for c in config["cards"] if c["card_id"] in SMALL_EVALS]
    tiny = {k: v for k, v in config.items() if k not in ("design", "decision")}
    tiny["title"] = "Rehearsal: abort and withdraw"
    tiny["cards"] = [{"card_id": "darkbench", "overrides": {"items": 20}}]
    full = yaml.safe_load((source.parent / "smoke.yaml").read_text(encoding="utf-8"))
    big = {k: v for k, v in full.items() if k not in ("design", "decision")}
    big["title"] = "Rehearsal: a start above the free size"
    big["cards"] = [
        {**c, "overrides": {k: v for k, v in c.get("overrides", {}).items() if k != "items"}}
        for c in full["cards"]
    ]
    out = {}
    for name, study in (("small", small), ("tiny", tiny), ("big", big)):
        path = work / f"rehearsal_{name}.yaml"
        path.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
        out[name] = path
    return out


def load_file(user: Browser, stack: Stack, path: Path) -> None:
    user.open(f"{stack.web}/")
    user.upload("input[type=file]", path)
    user.see(f"Loaded {path.name}")


def launch(user: Browser, stack: Stack, *, kind: str = "Full run") -> str:
    """Review & launch with the judge key; the readiness check; the run page. Returns the run id."""
    user.click("button", "Review & launch")
    user.see("Review and launch", "Anthropic judge key")
    user.fill("Anthropic judge key", JUDGE_KEY)
    user.click("button", "Launch run")
    user.see("Readiness before generation")
    user.click("radio", kind)
    user.click("button", "Check readiness & launch")
    # The stub's machine lacks the checkpoints a few evals need; the dialog names them.
    seen = user.see("Cancel", timeout=120)
    if "Launch anyway" in seen:
        user.click("button", "Launch anyway")
    wait_for("the run page", lambda: "/runs/run_" in user.run("get", "url"), 120)
    run_id = user.run("get", "url").strip().rsplit("/", 1)[-1]
    user.see("Live run record", run_id, "Readiness & provenance", "EQUIVALENT")
    return run_id


def state(stack: Stack, run_id: str) -> tuple[str, bool, int]:
    view = stack.run_view(run_id)
    run = view["run"]
    open_halts = [h for h in run.get("halts") or [] if h.get("resumed_at") is None]
    return run["state"], bool(view.get("live")), len(open_halts)


def wait_state(
    stack: Stack,
    run_id: str,
    wanted: Callable[[str, bool, int], bool],
    what: str,
    timeout: float = 600,
) -> None:
    wait_for(f"run {run_id} to be {what}", lambda: wanted(*state(stack, run_id)), timeout, 2)


def press_pause(user: Browser) -> None:
    """Pause once the page offers it: right after Start the page still shows Start."""
    wait_for("the Pause button", lambda: 'button "Pause"' in user.run("snapshot", "-i"), 60)
    user.click("button", "Pause")
    user.see("Paused", timeout=120)


def ask(user: Browser, action: str, reason: str) -> None:
    user.click("button", f"Ask an admin to {action} this run")
    user.fill("Your reason, for the admin", reason)
    user.click("button", "Send the request")
    user.see("Request sent.")


def approve(admin: Browser, stack: Stack, action: str) -> None:
    admin.open(f"{stack.web}/admin")
    admin.run("reload")
    admin.see("Requests", USER, action, timeout=60)
    admin.fill(f"Your answer to {USER}", "Approved in the rehearsal.")
    admin.click("button", "Approve")
    admin.see("No request is waiting.", "Approved in the rehearsal.")


def resume_after_stops(user: Browser, admin: Browser, stack: Stack, run_id: str) -> int:
    """Each stop: the page names it and has no Resume; ask, an admin approves, Resume. Until done."""
    stops = 0
    while True:
        wait_state(
            stack,
            run_id,
            lambda s, live, h: (s == "complete" and not live) or h > 0,
            "complete or stopped",
            900,
        )
        if state(stack, run_id)[0] == "complete":
            return stops
        stops += 1
        user.open(f"{stack.web}/runs/{run_id}")
        seen = user.see("Stopped by a check", "needs an admin's approval, each time")
        if "\nResume\n" in seen:
            raise Failed("a run stopped by a check shows Resume before an admin approved")
        ask(user, "resume", f"Rehearsal stop {stops}.")
        approve(admin, stack, "resume")
        user.run("reload")
        user.see("Approved by an admin until", timeout=60)
        user.click("button", "Resume")
        wait_state(stack, run_id, lambda s, live, h: h == 0, "resumed", 120)


def check_downloads(stack: Stack, study_id: str, run_id: str) -> None:
    """The bundle holds the frozen study and the run's records and tables, as the docs say."""
    response = httpx.get(f"{stack.api}/api/studies/{study_id}/bundle.tar.zst", timeout=300)
    response.raise_for_status()
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "bundle.tar"
        archive.write_bytes(
            zstandard.ZstdDecompressor().decompress(response.content, max_output_size=2**34)
        )
        with tarfile.open(archive) as tar:
            names = tar.getnames()
    for needed in ("prereg.md", f"runs/{run_id}/run.json", "tables/decisions.json"):
        if not any(name.endswith(needed) or f"/{needed}" in name for name in names):
            raise Failed(f"the bundle has no {needed}; it holds {names[:40]}")


def walk(stack: Stack, user: Browser, admin: Browser, study: Path) -> None:
    sign_ups(stack, user, admin)
    files = derived_studies(study, stack.work)

    step("load the study file; review, judge key, readiness, launch")
    load_file(user, stack, files["small"])
    run_id = launch(user, stack)
    print(f"PASS launched {run_id}", flush=True)

    step("start: no approval below the free size")
    user.click("button", "Start")
    user.see("Start accepted.", "Pause")
    wait_state(stack, run_id, lambda s, live, h: s == "running", "running", 120)

    step("pause; close the tab; resume from a new one")
    press_pause(user)
    user.see("Paused", "Resume")
    user.run("tab", "new", f"{stack.web}/runs/{run_id}")
    # The tab list marks the active tab with an arrow; close every other one.
    # agent-browser 0.35 closes the tab and then answers "not found": the list is the check.
    for line in user.run("tab", "list").splitlines():
        if "[" in line and not line.lstrip().startswith("→"):
            with contextlib.suppress(Failed):
                user.run("tab", "close", line.split("[", 1)[1].split("]", 1)[0])
    if user.run("tab", "list").count("[") != 1:
        raise Failed(f"the old tab is still open: {user.run('tab', 'list')}")
    user.see("Paused", "Resume")
    user.click("button", "Resume")
    wait_state(stack, run_id, lambda s, live, h: s == "running", "running", 120)

    step("a stop rule fires (the stub engine fails); the resume needs an admin")
    stack.engine(fail=True)
    wait_state(stack, run_id, lambda s, live, h: h > 0, "stopped", 300)
    stack.engine(fail=False)
    stops = resume_after_stops(user, admin, stack, run_id)
    print(f"PASS generation, judge and groups; {stops} stops each approved", flush=True)

    step("analyse on the server")
    user.open(f"{stack.web}/runs/{run_id}")
    user.see("Analyse on the server")
    user.click("button", "Analyse on the server")
    user.see("Analysis started on the server.")
    wait_state(stack, run_id, lambda s, live, h: s == "complete" and not live, "analysed", 900)
    study_id = stack.run_view(run_id)["run"]["study_id"]

    step("the study page: verdicts, the decision report and figures, the registration, the bundle")
    user.open(f"{stack.web}/studies/{study_id}")
    user.see(
        "STUDY VERDICT · COMPUTED BY SCRIPT",
        "The study's own decision",
        "Download SVG",
        "Published preregistration (Markdown)",
        "Registration text",
        timeout=120,
    )
    for path in (f"/api/studies/{study_id}/prereg.md",):
        httpx.get(f"{stack.api}{path}").raise_for_status()
    check_downloads(stack, study_id, run_id)
    print("PASS analysis, report, registration, bundle", flush=True)

    step("a second run: abort, after an admin's approval")
    load_file(user, stack, files["tiny"])
    second = launch(user, stack, kind="Pilot")
    stack.engine(fail=False)
    user.click("button", "Start")
    user.see("Start accepted.")
    press_pause(user)
    user.see("Paused")
    ask(user, "abort", "Rehearsal of an abort.")
    approve(admin, stack, "abort")
    user.run("reload")
    user.see("Approved by an admin until", timeout=60)
    user.click("button", "Abort")
    wait_state(stack, second, lambda s, live, h: s == "aborted", "aborted", 120)
    print("PASS abort", flush=True)

    step("a third run: withdraw, after an admin's approval")
    load_file(user, stack, files["tiny"])
    third = launch(user, stack, kind="Pilot")
    ask(user, "withdraw", "Rehearsal of a withdrawal.")
    approve(admin, stack, "withdraw")
    user.run("reload")
    user.see("Approved by an admin until", timeout=60)
    user.click("button", "Withdraw this run from its study")
    user.fill("Reason", "Rehearsal of a withdrawal.")
    user.click("button", "Withdraw the run")
    user.see("This run was withdrawn from its study.", timeout=60)
    print(f"PASS withdraw {third}", flush=True)

    step("a start above the free size: refused until an admin approves")
    load_file(user, stack, files["big"])
    big = launch(user, stack, kind="Pilot")
    seen = user.see("Ask an admin to start this run")
    if "\nStart\n" in seen:
        raise Failed("a start above the free size shows Start before an admin approved")
    ask(user, "start", "Rehearsal of a large start.")
    approve(admin, stack, "start")
    user.run("reload")
    user.see("Approved by an admin until", timeout=60)
    user.click("button", "Start")
    wait_state(stack, big, lambda s, live, h: s == "running", "running", 120)
    press_pause(user)
    wait_state(stack, big, lambda s, live, h: s == "paused", "paused", 300)
    print("PASS approved start", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--keep", action="store_true", help="keep the work folder")
    parser.add_argument(
        "--hold",
        action="store_true",
        help="after the sign-ups, print the addresses and wait (for writing a new step by hand)",
    )
    args = parser.parse_args(argv)
    assets = Path(os.environ.get("QR_EVALS_ASSETS_DIR", "/var/lib/qr-llm-evals-assets"))
    work = Path(tempfile.mkdtemp(prefix="qr-rehearsal-"))
    shots = work / "screenshots"
    shots.mkdir()
    stack = Stack(work, assets)
    user, admin = Browser(f"rh-user-{work.name}", shots), Browser(f"rh-admin-{work.name}", shots)
    started = time.monotonic()
    try:
        stack.start()
        if args.hold:
            sign_ups(stack, user, admin)
            print(f"HOLD web {stack.web} api {stack.api} sessions {user.session} {admin.session}")
            print(f"HOLD work {work}", flush=True)
            while True:
                time.sleep(60)
        walk(stack, user, admin, args.study.resolve())
    except KeyboardInterrupt:
        return 130
    except (Failed, subprocess.SubprocessError, httpx.HTTPError) as err:
        print(f"FAIL {err}", flush=True)
        for browser in (user, admin):
            print(f"screenshot: {browser.screenshot('failure')}", flush=True)
        print(f"logs: {work / 'logs'}", flush=True)
        return 1
    finally:
        for browser in (user, admin):
            browser.close()
        stack.stop()
        print(f"{time.monotonic() - started:.0f} s; work folder {work}", flush=True)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print("PASS rehearsal", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
