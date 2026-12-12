"""``scripts/release.sh``: the backend on the box and the web app move to one commit.

The script runs for real, against a bare repository in ``tmp_path`` as the remote and
a stand-in for ``ssh`` that plays the box: it keeps the bundle it is sent, and
"deploys" by recording the commit that was checked out.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

FAKE_SSH = r"""#!/usr/bin/env bash
# ssh <host> <command>: the box of the tests.
printf '%s\n' "$2" >> "$FAKE_BOX/log"
case $2 in
  "cat /opt/qr-llm-evals/current/DEPLOYED_COMMIT") cat "$FAKE_BOX/current" ;;
  *"cat > /tmp/qr-llm-evals-"*) cat > "$FAKE_BOX/bundle" ;;
  *"checkout --quiet --detach "*)
    [[ $2 =~ --detach\ ([0-9a-f]{40}) ]] && printf '%s\n' "${BASH_REMATCH[1]}" > "$FAKE_BOX/checkout"
    ;;
  *"scripts/deploy.sh"*)
    [[ ! -e $FAKE_BOX/deploy-refuses ]] || exit 1
    cp "$FAKE_BOX/current" "$FAKE_BOX/previous"
    cp "$FAKE_BOX/checkout" "$FAKE_BOX/current"
    ;;
  *"scripts/rollback.sh"*) cp "$FAKE_BOX/previous" "$FAKE_BOX/current" ;;
esac
"""


def _bash() -> str:
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    return bash


class Site:
    """A checkout with a remote, and the box behind the stand-in for ssh."""

    def __init__(self, tmp_path: Path) -> None:
        self.remote = tmp_path / "remote.git"
        self.work = tmp_path / "work"
        self.box = tmp_path / "box"
        for folder in (self.box, self.work / "scripts"):
            folder.mkdir(parents=True)
        self.ssh = tmp_path / "fake-ssh.sh"
        self.ssh.write_bytes(FAKE_SSH.encode("utf-8"))
        no_config = tmp_path / "gitconfig"
        no_config.write_text("", encoding="utf-8")
        self.env = {
            **os.environ,
            "FAKE_SSH": self.ssh.as_posix(),
            "FAKE_BOX": self.box.as_posix(),
            # A name that resolves nowhere: should the stand-in ever not be used, the
            # real ssh reaches no machine.
            "QR_BOX": "box.invalid",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.org",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.org",
            "GIT_CONFIG_GLOBAL": no_config.as_posix(),
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        self.git("init", "-q", "--bare", "-b", "main", str(self.remote), cwd=tmp_path)
        self.git("init", "-q", "-b", "main")
        self.git("remote", "add", "origin", self.remote.as_posix())
        shutil.copyfile(ROOT / "scripts/release.sh", self.work / "scripts/release.sh")
        self.first = self.commit("first")
        self.second = self.commit("second")
        self.git("push", "-q", "origin", "main")
        # The box runs the first commit.
        (self.box / "current").write_text(self.first + "\n", encoding="utf-8")

    def git(self, *args: str, cwd: Path | None = None) -> str:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd or self.work,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    def commit(self, text: str) -> str:
        (self.work / "file.txt").write_text(text, encoding="utf-8")
        self.git("add", "file.txt", "scripts/release.sh")
        self.git("commit", "-q", "-m", text)
        return self.git("rev-parse", "HEAD")

    def release(self, *args: str) -> subprocess.CompletedProcess[str]:
        # The stand-in is a shell function that the script inherits, so that it is used
        # whatever the search path of this machine's bash puts first.
        wrapper = (
            'ssh() { bash "$FAKE_SSH" "$@"; }; export -f ssh; exec bash scripts/release.sh "$@"'
        )
        return subprocess.run(
            [_bash(), "-c", wrapper, "release", *args],
            cwd=self.work,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def web(self) -> str | None:
        """The commit of the remote's ``release`` branch, which Cloudflare builds."""
        heads = self.git("ls-remote", "--heads", "origin", "release")
        return heads.split()[0] if heads else None

    def asked(self) -> list[str]:
        log = self.box / "log"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


@pytest.fixture
def site(tmp_path: Path) -> Site:
    return Site(tmp_path)


def test_a_release_moves_the_box_and_then_the_web_app(site: Site) -> None:
    """A push to main deployed the web app by itself while the box kept its old backend."""
    done = site.release()
    assert done.returncode == 0, done.stderr
    assert (site.box / "current").read_text(encoding="utf-8").strip() == site.second
    assert site.web() == site.second
    carried, checked_out, deployed, asked_commit = site.asked()
    assert carried.endswith(f"cat > /tmp/qr-llm-evals-{site.second[:12]}.bundle")
    assert f"checkout --quiet --detach {site.second}" in checked_out
    assert deployed == "cd /srv/qr-llm-evals && sudo bash scripts/deploy.sh  HEAD"
    assert asked_commit == "cat /opt/qr-llm-evals/current/DEPLOYED_COMMIT"
    # What was carried is a bundle that holds the commit, and no name is left behind here.
    assert (site.box / "bundle").read_bytes().startswith(b"# v")
    assert site.git("for-each-ref", "refs/qr-release") == ""


def test_the_web_app_stays_when_the_box_refuses(site: Site) -> None:
    (site.box / "deploy-refuses").write_text("", encoding="utf-8")
    done = site.release("--force")
    assert done.returncode != 0
    assert site.web() is None
    assert site.asked()[-1].endswith("sudo bash scripts/deploy.sh --force HEAD")


def test_the_web_app_stays_when_the_box_runs_another_commit(site: Site) -> None:
    done = site.release()
    assert done.returncode == 0
    # A deploy that "succeeds" and leaves the box on the first commit: the web app is not moved.
    third = site.commit("third")
    site.git("push", "-q", "origin", "main")
    site.ssh.write_bytes(
        FAKE_SSH.replace('cp "$FAKE_BOX/checkout" "$FAKE_BOX/current"', ":").encode("utf-8")
    )
    done = site.release()
    assert done.returncode != 0 and "the web app was not moved" in done.stderr
    assert site.web() == site.second != third


def test_a_rollback_takes_the_web_app_back(site: Site) -> None:
    assert site.release().returncode == 0
    done = site.release("--rollback")
    assert done.returncode == 0, done.stderr
    assert site.web() == site.first
    assert site.asked()[-2] == "cd /srv/qr-llm-evals && sudo bash scripts/rollback.sh "


def test_web_only_follows_the_box(site: Site) -> None:
    done = site.release("--web")
    assert done.returncode == 0, done.stderr
    assert site.web() == site.first
    assert site.asked() == ["cat /opt/qr-llm-evals/current/DEPLOYED_COMMIT"]


def test_a_commit_that_is_not_on_the_remote_is_refused(site: Site) -> None:
    """Cloudflare builds the web app from GitHub: a local commit could never be built."""
    local = site.commit("not pushed")
    done = site.release(local)
    assert done.returncode != 0 and "push it first" in done.stderr
    assert site.asked() == [] and site.web() is None


def test_a_dry_run_changes_nothing(site: Site) -> None:
    done = site.release("--dry-run")
    assert done.returncode == 0, done.stderr
    assert site.asked() == [] and site.web() is None
    assert site.git("for-each-ref", "refs/qr-release") == ""
    said = done.stdout
    assert "would run: git bundle create" in said
    assert "scripts/deploy.sh" in said and f"+{site.second}:refs/heads/release" in said


def test_options_that_do_not_fit_are_refused(site: Site) -> None:
    for args in (["--rollback", "main"], ["--web", "main"], ["--nonsense"], ["a", "b"]):
        done = site.release(*args)
        assert done.returncode != 0 and "usage:" in done.stderr, args
    assert site.asked() == []
