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
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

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


def walk(stack: Stack, user: Browser, admin: Browser, study: Path) -> None:
    sign_ups(stack, user, admin)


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
