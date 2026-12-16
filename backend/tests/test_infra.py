"""Deployment contracts; no live host, token, or paid generation required."""

from __future__ import annotations

import configparser
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def bash_binary() -> str:
    # Git Bash, not the Windows WSL launcher without an installed distro.
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable; static safety assertions still run")
    return bash


def test_unit_parses_and_is_hardened() -> None:
    name = "qr-llm-evals"
    unit = configparser.ConfigParser(interpolation=None, strict=False)
    unit.optionxform = str
    unit.read_string(read(f"infra/{name}.service"))
    assert set(unit.sections()) == {"Unit", "Service", "Install"}
    service = unit["Service"]
    assert service["User"] == service["Group"] == "qr-llm-evals"
    assert service["ProtectSystem"] == "strict"
    for option in ("NoNewPrivileges", "ProtectHome", "PrivateTmp", "PrivateDevices"):
        assert service[option] == "true"
    assert service["CapabilityBoundingSet"] == ""
    assert service["UMask"] == "0077"
    assert service["LimitCORE"] == "0"
    assert unit["Install"]["WantedBy"] == "multi-user.target"
    assert service["ExecStart"].endswith(" -m qr_llm_evals.entrypoint")
    assert service["WorkingDirectory"] == "/opt/qr-llm-evals/current"
    assert service["StateDirectory"] == "qr-llm-evals"
    assert "EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env" in read(f"infra/{name}.service")


def _unit(name: str) -> configparser.ConfigParser:
    unit = configparser.ConfigParser(interpolation=None, strict=False)
    unit.optionxform = str
    unit.read_string(read(f"infra/{name}"))
    return unit


def test_the_unit_starts_while_the_engine_loads_and_keeps_trying() -> None:
    """After a reboot the engine needs minutes. The unit ran the strict preflight, failed
    three times in fifteen seconds on the engine warning and stayed down for good."""
    unit = _unit("qr-llm-evals.service")
    service = unit["Service"]
    # The unit's own start lets a warning pass; a fatal check (exit 2) still refuses.
    assert service["ExecStartPre"].endswith(" -m qr_llm_evals.preflight --warnings-ok")
    # A start that is refused is tried again for ever, at intervals that grow to 5 minutes.
    assert unit["Unit"]["StartLimitIntervalSec"] == "0" and "StartLimitBurst" not in unit["Unit"]
    assert service["Restart"] == "on-failure"
    assert (service["RestartSec"], service["RestartSteps"]) == ("5", "6")
    assert service["RestartMaxDelaySec"] == "300"
    # A deploy stays strict: it asks without the option, before it switches releases.
    rollback = read("scripts/rollback.sh")
    assert 'preflight() { as_service "$1" -m qr_llm_evals.preflight; }' in rollback
    assert "--warnings-ok" not in rollback + read("scripts/deploy.sh")


def test_backup_units_and_script() -> None:
    assert _unit("qr-llm-evals-backup.service")["Service"]["ExecStart"] == (
        "/usr/local/sbin/qr-llm-evals-backup"
    )
    timer = _unit("qr-llm-evals-backup.timer")
    assert timer["Timer"]["Persistent"] == "true"
    assert timer["Install"]["WantedBy"] == "timers.target"
    # What the script does is in test_backup.py. Here: it is the file a deploy installs.
    assert not (ROOT / "infra/qr-llm-evals-backup.sh").exists()
    assert '"0755 infra/qr-llm-evals-backup.py /usr/local/sbin/qr-llm-evals-backup"' in read(
        "scripts/rollback.sh"
    )


def test_pull_backup_script_never_touches_the_box() -> None:
    raw = (ROOT / "scripts/pull-backup.sh").read_bytes()
    assert b"\r" not in raw
    subprocess.run([bash_binary(), "-n", "scripts/pull-backup.sh"], cwd=ROOT, check=True)
    script = raw.decode("utf-8")
    # every command run on the box reads; the only thing started is the backup itself
    remote = re.findall(r'ssh "\$BOX" [\'"](.+?)[\'"]\s*(?:\)|>|\||$)', script, flags=re.M)
    assert remote, "no remote commands found"
    for command in remote:
        assert not re.search(r"\b(rm|mv|dd|truncate|tee)\b", command), command
    # local removals are only of a download that failed its check
    removals = [line.strip() for line in script.splitlines() if re.search(r"\brm\s", line)]
    assert removals and all('.part"' in line for line in removals)
    assert "sha256sum" in script and "tar -tzf" in script


def test_keys_file_watcher_grants_read_only() -> None:
    path = _unit("qr-llm-evals-keys-perms.path")
    assert path["Path"]["PathChanged"] == "/etc/qr-llm-api/api-keys.json"
    assert path["Path"]["Unit"] == "qr-llm-evals-keys-perms.service"
    service = read("infra/qr-llm-evals-keys-perms.service")
    assert "chmod 0640 /etc/qr-llm-api/api-keys.json" in service
    assert "chgrp qr-llm-evals" in service
    assert "chown" not in service and "o+" not in service and "0644" not in service


def test_no_tunnel_connector_is_shipped() -> None:
    # The API hostname is a public hostname on qr-llm-api's tunnel; a second
    # connector here would need its own token and compete for the hostname.
    names = sorted(p.name for p in (ROOT / "infra").iterdir())
    assert not [n for n in names if "cloudflared" in n], names
    assert "cloudflared" not in read("scripts/deploy.sh")


def test_example_variables_documented_and_secrets_separated() -> None:
    reference = read("infra/ENV_REFERENCE.md")
    backend = read("infra/qr-llm-evals.env.example")
    for name in re.findall(r"^([A-Z][A-Z0-9_]*)=", backend, re.M):
        assert f"| `{name}` |" in reference, name
    assert "QR_EVALS_BIND_HOST=127.0.0.1" in backend
    assert "QR_EVALS_BIND_PORT=8830" in backend
    assert "QR_EVALS_CORS_ORIGINS=https://evals.entropic.science" in backend
    assert "TUNNEL_TOKEN=" not in backend
    assert not re.search(r"^(OPENAI|ANTHROPIC|OPENROUTER)_API_KEY=", backend, re.M)


@pytest.mark.parametrize(
    "name", ["deploy", "rollback", "install-extras", "release", "pull-backup", "pilot-web"]
)
def test_shell_syntax(name: str) -> None:
    subprocess.run([bash_binary(), "-n", f"scripts/{name}.sh"], cwd=ROOT, check=True)
    assert b"\r" not in (ROOT / "scripts" / f"{name}.sh").read_bytes()


def test_deploy_static_safety_contract() -> None:
    script = read("scripts/deploy.sh")
    assert "git status --porcelain --untracked-files=all" in script
    assert script.index("dirty tree; commit first") < script.index("git archive")
    assert 'git archive --format=tar "$COMMIT"' in script
    assert "--require-hashes" in script
    # The extras are installed by the release's own script, before the package and pip check.
    extras = 'bash "$RELEASE/scripts/install-extras.sh" "$RELEASE/.venv/bin/python" "$RELEASE"'
    assert script.index('-r "$RELEASE/requirements.lock"') < script.index(extras)
    assert script.index(extras) < script.index("-m pip check")
    assert 'activate "$RELEASE" "$OLD"' in script
    rollback = read("scripts/rollback.sh")
    assert "flock -n 9" in rollback
    assert rollback.index('preflight "$target" || return 1') < rollback.index(
        'flip "$target" "$ROOT/current"'
    )
    assert 'd.get("commit")==sys.argv[1]' in rollback
    # The one removal is of an old release, which a deploy builds again from its commit.
    removals = [
        line.strip() for line in (script + rollback).splitlines() if re.search(r"\brm\s", line)
    ]
    assert removals == ['rm -rf --one-file-system -- "$path" || return 1']
    # The cards are asked as the service is, not as root without its environment file.
    cards = next(line for line in script.splitlines() if "preflight --cards" in line)
    assert cards.startswith('as_service "$RELEASE" -m qr_llm_evals.preflight --cards')
    assert "env PYTHONPATH" not in script


#: scripts/rollback.sh as deploy.sh sources it, each step a stub that writes its name.
_STUB_ROLLBACK = """
FORCE=${FORCE:-0}
fail() { echo "$*" >&2; exit 1; }
step() { echo "$1" >> "$STEPS"; }
lock_deployment() { step lock; }
check_mail_secret() { step mail; [[ $MAIL_OK == 1 ]] || fail "refusing: mail"; }
ensure_key_file() { step key; }
release_path() { echo "$1"; }
readlink() { echo "$ROOT/current/infra/qr-llm-evals.service"; }
working_runs() { step look; echo "$RUNS"; }
preflight() { step preflight; }
"""


@pytest.mark.parametrize(
    ("args", "mail_ok", "runs", "steps", "last_line"),
    [
        (["--check"], "1", "idle", ["lock", "mail", "key", "look"], "Nothing was changed."),
        ([], "0", "idle", ["lock", "mail"], "refusing: mail"),
        ([], "1", "working", ["lock", "mail", "key", "look"], "(docs/SETUP_GUIDE.md, section 3)"),
    ],
)
def test_deploy_refuses_or_only_checks_before_it_builds_a_release(
    tmp_path: Path, args: list[str], mail_ok: str, runs: str, steps: list[str], last_line: str
) -> None:
    """The lock, then the mail check, then the look for a working run; a refusal or
    --check ends there, before a release folder exists."""
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(ROOT / "scripts" / "deploy.sh", tmp_path / "scripts" / "deploy.sh")
    (tmp_path / "scripts" / "rollback.sh").write_text(_STUB_ROLLBACK, encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run([*git, "add", "scripts"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "x"], cwd=tmp_path, check=True)
    root = tmp_path / "root"
    (root / "releases").mkdir(parents=True)
    result = subprocess.run(
        [bash_binary(), "scripts/deploy.sh", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "ROOT": root.as_posix(),
            "STEPS": (tmp_path / "steps").as_posix(),
            "MAIL_OK": mail_ok,
            "RUNS": runs,
        },
    )
    assert (tmp_path / "steps").read_text(encoding="utf-8").split() == steps
    assert result.returncode == (0 if args else 1)
    assert (result.stdout + result.stderr).strip().endswith(last_line)
    assert list((root / "releases").iterdir()) == []


def test_dirty_checkout_refused_before_privileged_work(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("deploy", "rollback"):
        shutil.copyfile(ROOT / "scripts" / f"{name}.sh", scripts / f"{name}.sh")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    result = subprocess.run(
        [bash_binary(), "scripts/deploy.sh"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "dirty tree; commit first" in result.stderr
    assert not (tmp_path / "releases").exists()


@pytest.mark.parametrize(
    ("preflight_ok", "candidate_ok", "expected"),
    [
        (False, True, ["preflight candidate", "status 1"]),
        (
            True,
            True,
            [
                "preflight candidate",
                "guard candidate old",
                "checks candidate",
                "flip candidate /opt/qr-llm-evals/current",
                "systemctl daemon-reload",
                "systemctl restart qr-llm-evals.service",
                "health candidate",
                "flip old /opt/qr-llm-evals/previous",
                "refresh candidate",
                "status 0",
            ],
        ),
        (
            True,
            False,
            [
                "preflight candidate",
                "guard candidate old",
                "checks candidate",
                "flip candidate /opt/qr-llm-evals/current",
                "systemctl daemon-reload",
                "systemctl restart qr-llm-evals.service",
                "health candidate",
                "flip old /opt/qr-llm-evals/current",
                "systemctl daemon-reload",
                "systemctl restart qr-llm-evals.service",
                "health old",
                "status 1",
            ],
        ),
    ],
)
def test_activation_order_and_recovery(
    preflight_ok: bool, candidate_ok: bool, expected: list[str]
) -> None:
    # Mock every host-changing helper; execute real activation control flow only.
    code = f"""source scripts/rollback.sh
preflight() {{ echo "preflight $1"; return {0 if preflight_ok else 1}; }}
guard_runs() {{ echo "guard $*"; }}
guard_checks() {{ echo "checks $1"; }}
flip() {{ echo "flip $1 $2"; }}
systemctl() {{ echo "systemctl $*"; }}
health() {{ echo "health $1"; [[ $1 == old ]] || return {0 if candidate_ok else 1}; }}
refresh_installed() {{ echo "refresh $1"; }}
status=0
activate candidate old || status=$?
echo "status $status"
"""
    result = subprocess.run(
        [bash_binary(), "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == expected


def _bash(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` after sourcing the release helpers, with nothing of the host touched."""
    return subprocess.run(
        [bash_binary(), "-c", "source scripts/rollback.sh\n" + code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **env},
    )


#: What ``preflight --runs`` of a release answers: its standard output and its exit code.
NO_RUN = ("qr-llm-evals runs: none", 0)
WORKING = ("qr-llm-evals runs: 1 being worked on", 3)
BEFORE_THE_OPTION = ("", 0)  # an older release ignores --runs and runs its checks


def _asked(active: bool, **answers: tuple[str, int]) -> str:
    """Bash that replaces the service state and each release's answer to ``--runs``."""
    cases = "\n".join(
        f'    {release}) echo "{out}"; return {status} ;;'
        for release, (out, status) in answers.items()
    )
    return f"""systemctl() {{ [[ $1 == is-active ]] && return {0 if active else 3}; }}
as_service() {{
  echo "asked $1" >&2
  case $1 in
{cases}
  esac
}}
"""


@pytest.mark.parametrize(
    ("active", "answers", "found", "asked"),
    [
        # No backend is running, so a restart interrupts nothing and nobody is asked.
        (False, {"new": WORKING}, "none", []),
        (True, {"new": NO_RUN}, "none", ["new"]),
        (True, {"new": WORKING}, "working", ["new"]),
        # A release from before the option cannot answer: the next one is asked.
        (True, {"old": BEFORE_THE_OPTION, "new": WORKING}, "working", ["old", "new"]),
        (True, {"old": BEFORE_THE_OPTION, "new": NO_RUN}, "none", ["old", "new"]),
        # Silence is never taken for "no run".
        (True, {"old": BEFORE_THE_OPTION}, "unknown", ["old"]),
    ],
)
def test_whether_a_restart_would_interrupt_a_run(
    active: bool, answers: dict[str, tuple[str, int]], found: str, asked: list[str]
) -> None:
    result = _bash(_asked(active, **answers) + f"working_runs {' '.join(answers)} ''\n")
    assert result.stdout.split() == [found]
    assert result.stderr.split() == [word for release in asked for word in ("asked", release)]


@pytest.mark.parametrize(
    ("answer", "force", "status", "said"),
    [
        (NO_RUN, "0", 0, ""),
        (WORKING, "0", 1, "refusing: pause each run on its page"),
        (BEFORE_THE_OPTION, "0", 1, "Cannot tell whether the backend is working on a run"),
        (WORKING, "1", 0, "--force: restarting anyway"),
    ],
)
def test_a_restart_is_refused_while_a_run_is_worked_on_unless_forced(
    answer: tuple[str, int], force: str, status: int, said: str
) -> None:
    """A deploy during generation cut the replies in flight and took the run's keys."""
    code = _asked(True, new=answer) + "status=0\nguard_runs new || status=$?\necho $status\n"
    result = _bash(code, FORCE=force)
    assert result.stdout.split() == [str(status)]
    assert said in result.stderr


@pytest.mark.parametrize(
    ("answer", "allow", "status", "said"),
    [
        (("qr-llm-evals checks: none", 0), "0", 0, ""),
        (("qr-llm-evals checks: 1 would not resume under version 7", 4), "0", 1, "refusing"),
        (
            ("qr-llm-evals checks: 1 would not resume under version 7", 4),
            "1",
            0,
            "activating anyway",
        ),
    ],
)
def test_a_release_with_other_checks_is_refused_while_a_designed_run_waits_for_them(
    answer: tuple[str, int], allow: str, status: int, said: str
) -> None:
    """A paused run of a designed study would not resume under other checks (audit A2-007)."""
    out, code = answer
    script = (
        f'as_service() {{ echo "{out}"; return {code}; }}\n'
        "status=0\nguard_checks new || status=$?\necho $status\n"
    )
    result = _bash(script, ALLOW_CHECKS_CHANGE=allow)
    assert result.stdout.split() == [str(status)]
    assert said in result.stderr


def test_a_refused_restart_switches_nothing() -> None:
    code = """preflight() { echo "preflight $1"; }
guard_runs() { echo "guard $*"; return 1; }
flip() { echo "flip $1 $2"; }
systemctl() { echo "systemctl $*"; }
status=0
activate candidate old || status=$?
echo "status $status"
"""
    assert _bash(code).stdout.splitlines() == [
        "preflight candidate",
        "guard candidate old",
        "status 1",
    ]


def test_old_releases_are_removed_and_never_one_in_use(tmp_path: Path) -> None:
    """Fifteen releases, 11 GB, were on the box on 12 December 2026; none was ever removed."""
    releases = tmp_path / "releases"
    names = [f"202612{day:02d}T120000Z-{day:012x}" for day in range(1, 9)]
    for name in [*names, "not-a-release"]:
        (releases / name).mkdir(parents=True)
        (releases / name / "release.env").write_text("x\n", encoding="utf-8")
    try:
        # current is the newest; previous is older than everything that is kept.
        os.symlink(releases / names[7], tmp_path / "current", target_is_directory=True)
        os.symlink(releases / names[0], tmp_path / "previous", target_is_directory=True)
    except OSError:
        pytest.skip("this machine cannot make a symbolic link")
    code = f"""ROOT=$(cd "{tmp_path.as_posix()}" && pwd -P)
KEEP_RELEASES=3
release_in_use() {{ [[ $1 == */{names[2]} ]]; }}
prune_releases
"""
    out = _bash(code).stdout.splitlines()
    # The newest three stay, with current among them; previous and a release that a
    # process runs from stay although they are older; a folder of another name is not ours.
    assert sorted(p.name for p in releases.iterdir()) == sorted(
        [names[0], names[2], names[5], names[6], names[7], "not-a-release"]
    )
    assert out == [
        f"removed old release {names[4]}",
        f"removed old release {names[3]}",
        f"kept old release {names[2]}: a process still runs from it",
        f"removed old release {names[1]}",
    ]
    # deploy.sh prunes after the new release is healthy; a rollback removes nothing.
    deploy, rollback = read("scripts/deploy.sh"), read("scripts/rollback.sh")
    assert deploy.index('activate "$RELEASE" "$OLD"') < deploy.index("prune_releases ||")
    # In rollback.sh the function is defined and never called.
    assert "prune_releases() {" in rollback
    assert not [ln for ln in rollback.splitlines() if re.match(r"\s*prune_releases\b(?!\(\))", ln)]


def _refresh(release: Path, root: Path, *, active: bool = True) -> list[str]:
    """Run the real ``refresh_installed`` with the host-changing commands replaced."""
    code = f"""source scripts/rollback.sh
install() {{ cp -- "${{@: -2:1}}" "${{@: -1}}"; echo "install $6 ${{@: -1}}"; }}
systemctl() {{ echo "systemctl $*"; [[ $1 != is-active ]] || return {0 if active else 3}; }}
status=0
refresh_installed "{release.as_posix()}" || status=$?
echo "status $status"
"""
    result = subprocess.run(
        [bash_binary(), "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "INSTALL_ROOT": root.as_posix()},
    )
    return [line.replace(root.as_posix(), "") for line in result.stdout.splitlines()]


def test_a_deploy_installs_again_the_copies_that_changed(tmp_path: Path) -> None:
    """The backup script and the sandbox unit are copied out of a release when they are set
    up. After the deploy of 12 December 2026 both were still the old ones."""
    release, root = tmp_path / "release", tmp_path / "root"
    shutil.copytree(ROOT / "infra", release / "infra")
    units, sbin = root / "etc/systemd/system", root / "usr/local/sbin"
    units.mkdir(parents=True)
    sbin.mkdir(parents=True)
    backup, socket = sbin / "qr-llm-evals-backup", units / "qr-llm-evals-sandbox.socket"
    worker = units / "qr-llm-evals-sandbox@.service"
    # Installed and stale, installed and current, and never installed (the backup units).
    backup.write_text("old script\n", encoding="utf-8")
    socket.write_text("old socket\n", encoding="utf-8")
    shutil.copyfile(release / "infra/qr-llm-evals-sandbox@.service", worker)

    assert _refresh(release, root) == [
        "install 0755 /usr/local/sbin/qr-llm-evals-backup",
        "refreshed /usr/local/sbin/qr-llm-evals-backup",
        "install 0644 /etc/systemd/system/qr-llm-evals-sandbox.socket",
        "refreshed /etc/systemd/system/qr-llm-evals-sandbox.socket",
        "systemctl daemon-reload",
        "systemctl is-active --quiet qr-llm-evals-sandbox.socket",
        "systemctl restart qr-llm-evals-sandbox.socket",
        "status 0",
    ]
    assert backup.read_bytes() == (release / "infra/qr-llm-evals-backup.py").read_bytes()
    assert socket.read_bytes() == (release / "infra/qr-llm-evals-sandbox.socket").read_bytes()
    # What the operator did not install stays absent.
    assert not (units / "qr-llm-evals-backup.timer").exists()
    # Nothing differs now: no file is written and systemd is not asked anything.
    assert _refresh(release, root) == ["status 0"]
    # A unit that is not running is not started by a deploy.
    socket.write_text("old socket\n", encoding="utf-8")
    assert "systemctl restart qr-llm-evals-sandbox.socket" not in _refresh(
        release, root, active=False
    )


def test_every_file_the_setup_guide_copies_out_of_a_release_is_refreshed() -> None:
    guide, script = read("docs/SETUP_GUIDE.md"), read("scripts/rollback.sh")
    copied = set(
        re.findall(r"infra/(qr-llm-evals-[\w@.-]+\.(?:py|service|timer|socket|path))", guide)
    )
    # The main unit and the pilot's are symlinks into the current release and follow it.
    copied -= {"qr-llm-evals.service", "qr-llm-evals-pilot@.service"}
    listed = set(re.findall(r'"\d{4} infra/(\S+) /', script))
    assert copied == listed and len(listed) == 7
    assert 'refresh_installed "$target"' in script
    assert "refreshes" in guide and "scripts/deploy.sh" in guide


def _wrangler_config() -> dict[str, Any]:
    # JSONC: whole-line comments only, which is all the file uses.
    lines = read("wrangler.jsonc").splitlines()
    return json.loads("\n".join(line for line in lines if not line.lstrip().startswith("//")))


def test_web_worker_config_and_spa_fallback() -> None:
    config = _wrangler_config()
    assert config["name"] == "qr-llm-evals"
    assert config["assets"] == {
        "directory": "./apps/web/dist",
        "not_found_handling": "single-page-application",
    }
    # Assets only: no Worker script, bindings, routes or variables.
    assert set(config) == {"$schema", "name", "compatibility_date", "assets", "previews"}
    # `npx wrangler preview` (the build of every branch but main) refuses a
    # config without the block. Empty: a preview has no settings of its own.
    assert config["previews"] == {}
    # The Pages-style catch-all rule is replaced by not_found_handling above.
    assert not (ROOT / "apps/web/public/_redirects").exists()


def test_web_security_headers() -> None:
    headers = read("apps/web/public/_headers")
    policy = next(line for line in headers.splitlines() if "Content-Security-Policy:" in line)
    directives = dict(
        part.strip().split(" ", 1)
        for part in policy.split(": ", 1)[1].split(";")
        if " " in part.strip()
    )
    assert directives["connect-src"] == "https://evals-api.entropic.science"
    assert directives["script-src"] == "'self'"
    assert directives["object-src"] == directives["frame-ancestors"] == "'none'"
    assert "'unsafe-eval'" not in policy
    assert "X-Content-Type-Options: nosniff" in headers


@pytest.mark.parametrize("flip_ok", [True, False])
def test_first_install_failure_and_failed_flip(flip_ok: bool) -> None:
    code = f"""source scripts/rollback.sh
preflight() {{ return 0; }}
guard_runs() {{ return 0; }}
guard_checks() {{ return 0; }}
flip() {{ echo flip; return {0 if flip_ok else 1}; }}
systemctl() {{ echo "systemctl $*"; }}
health() {{ return 1; }}
status=0
activate candidate '' || status=$?
echo "status $status"
"""
    result = subprocess.run(
        [bash_binary(), "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    if flip_ok:
        assert result.stdout.splitlines() == [
            "flip",
            "systemctl daemon-reload",
            "systemctl restart qr-llm-evals.service",
            "systemctl stop qr-llm-evals.service",
            "status 1",
        ]
        assert "First deployment failed" in result.stderr
    else:
        assert result.stdout.splitlines() == ["flip", "status 1"]


# ── lock files of the extras ─────────────────────────────────────────────────

LOCKED_EXTRAS = ("analysis", "inspect", "metrics", "mask", "ifbench")
_PIN = re.compile(r"^([A-Za-z0-9_.-]+)==(\S+)", re.M)


def _requirements(text: str) -> list[str]:
    """The requirement blocks of a lock file: a pin line and its continuation lines."""
    body = "\n".join(line for line in text.splitlines() if not line.startswith(("#", "--")))
    return [block for block in re.split(r"\n(?=\S)", body) if block.strip()]


def _extras_of_pyproject() -> dict[str, list[str]]:
    import tomllib

    return dict(tomllib.loads(read("pyproject.toml"))["project"]["optional-dependencies"])


def test_every_extra_the_box_installs_has_a_hashed_lock() -> None:
    script = read("scripts/install-extras.sh")
    assert f"for extra in {' '.join(LOCKED_EXTRAS)}; do" in script
    assert script.count("--require-hashes") == 1 and "--no-deps" in script
    # Every extra but the development tools has a lock, and the generator writes each one.
    assert set(_extras_of_pyproject()) - {"dev"} == set(LOCKED_EXTRAS)
    generator = read("scripts/gen_extra_locks.py")
    runtime = dict(_PIN.findall(read("requirements.lock")))
    shared: dict[str, dict[str, str]] = {}
    for extra in LOCKED_EXTRAS:
        assert f'"{extra}": ' in generator, extra
        text = read(f"requirements-{extra}.lock")
        assert "Generated by `python scripts/gen_extra_locks.py`" in text, extra
        blocks = _requirements(text)
        assert blocks, extra
        for block in blocks:
            # Nothing without a version and a hash: pip refuses the rest with --require-hashes.
            assert _PIN.match(block) and "--hash=sha256:" in block, (extra, block[:60])
        pins = dict(_PIN.findall(text))
        # The runtime pins are all there, unchanged.
        assert {name: pins.get(name) for name in runtime} == runtime, extra
        for name, version in pins.items():
            shared.setdefault(name.lower().replace("_", "-"), {})[extra] = version
    # The extras share one environment, so they agree on every package two of them pin.
    disagree = {name: by for name, by in shared.items() if len(set(by.values())) > 1}
    assert disagree == {}


def test_torch_is_the_cpu_build() -> None:
    text = read("requirements-metrics.lock")
    assert re.search(r"^torch==\S+\+cpu \\$", text, re.M)
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in text.splitlines()
    # The CPU wheel brings no CUDA runtime, which the box's GPUs are not to be asked for.
    assert not re.search(r"^(nvidia-|triton)", text, re.M)
    for extra in set(LOCKED_EXTRAS) - {"metrics"}:
        assert "--extra-index-url" not in read(f"requirements-{extra}.lock"), extra


def test_git_pins_are_the_ones_of_pyproject() -> None:
    lines = [
        line.split()
        for line in read("requirements-git.lock").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    from_git = {
        (extra, requirement.replace(" ", ""))
        for extra, requirements in _extras_of_pyproject().items()
        for requirement in requirements
        if "git+" in requirement
    }
    assert {(extra, f"{dist}@{source}") for extra, dist, _commit, source in lines} == from_git
    for extra, dist, commit, source in lines:
        assert extra in LOCKED_EXTRAS and re.fullmatch(r"[0-9a-f]{40}", commit), dist
        assert source.startswith("git+https://") and f"@{commit}" in source, dist
        # The package is in no hashed file: pip would refuse the whole file.
        assert f"{dist} @" not in read(f"requirements-{extra}.lock")
    # ifbench: the commit the eval checks its installed verifier against.
    source = read("evals/ifbench/task.py")
    ifbench = next(commit for _extra, dist, commit, _source in lines if dist == "ifbench")
    assert f'"{ifbench}"' in source
    script = read("scripts/install-extras.sh")
    assert 'pip install --no-deps "$dist @ $source"' in script
    assert 'fail "$dist was not installed from $commit"' in script
    assert "ifbench/.nltk_data" in script
    assert not re.search(r"\brm\s", script)


def test_pull_backup_can_take_one_study_and_leave_out_the_token_records() -> None:
    script = (ROOT / "scripts/pull-backup.sh").read_text(encoding="utf-8")
    # The study id reaches a command on the box, so it is checked first.
    assert "[[ $study =~ ^[A-Za-z0-9._-]+$" in script
    # Both files of token records: the frames, and the plain file of an older run.
    assert "--exclude=tier0.jsonl --exclude=tier0.jsonl.zst --exclude=\\*.eval" in script
    assert "! -name tier0.jsonl ! -name tier0.jsonl.zst ! -name \\*.eval" in script
    # A slim archive is named so, and cannot be taken for the full copy.
    assert "name=$folder-slim" in script
    # The pilot instance's runs are a copy of their own on the box, and an archive of their own.
    assert "--pilot) folder=runs-pilot; runs=1 ;;" in script
    assert "$REMOTE/runs/" not in script


# ── mail: the relay password's file ───────────────────────────────────────────

SECRET_PATH = "/etc/qr-llm-evals/smtp-password"


@pytest.mark.parametrize(
    ("settings", "readable", "mode", "refusal"),
    [
        # Mail off: the file is not looked at.
        ("QR_EVALS_MAIL_ENABLED=0\n", False, "644", None),
        ("QR_EVALS_MAIL_ENABLED=1\n", True, "640", None),
        (
            "QR_EVALS_MAIL_ENABLED=1\n",
            False,
            "640",
            "refusing: the service user qr-llm-evals cannot read the mail password file",
        ),
        (
            'QR_EVALS_MAIL_ENABLED="yes"\n',
            True,
            "644",
            f"refusing: the mail password file {SECRET_PATH} is readable by everyone (mode 644)",
        ),
    ],
)
def test_the_deploy_refuses_mail_whose_password_file_is_set_wrong(
    tmp_path: Path, settings: str, readable: bool, mode: str, refusal: str | None
) -> None:
    env = tmp_path / "qr-llm-evals.env"
    env.write_text(settings + f"QR_EVALS_SMTP_PASSWORD_FILE={SECRET_PATH}\n", encoding="utf-8")
    code = (
        "source scripts/rollback.sh\n"
        f'service_can_read() {{ echo "read $1" >&2; return {0 if readable else 1}; }}\n'
        f"file_mode() {{ echo {mode}; }}\n"
        "check_mail_secret && echo passed\n"
    )
    result = subprocess.run(
        [bash_binary(), "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "ENV_FILE": env.as_posix()},
    )
    if refusal is None:
        assert (result.returncode, result.stdout) == (0, "passed\n")
        return
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.splitlines()[-1].startswith(refusal)
    fix = (
        "sudo install -d -o root -g qr-llm-evals -m 0710 /etc/qr-llm-evals; "
        f"sudo chown root:qr-llm-evals {SECRET_PATH} && sudo chmod 0640 {SECRET_PATH}"
    )
    assert result.stderr.splitlines()[-1].endswith(fix)


@pytest.mark.parametrize("check", ["0", "1"])
def test_the_deploy_makes_the_key_file_of_the_saved_keys_once(tmp_path: Path, check: str) -> None:
    """Missing: made with 64 hex characters, or only named under --check. Then checked."""
    key_file = tmp_path / "etc" / "key-encryption"
    env = tmp_path / "qr-llm-evals.env"
    env.write_text(f"QR_EVALS_KEY_ENCRYPTION_FILE={key_file.as_posix()}\n", encoding="utf-8")
    code = (
        "source scripts/rollback.sh\n"
        # No root here: the owner and the mode are the box's; the file and its content are not.
        'install() { mkdir -p -- "${@: -1}"; }\n'
        "chown() { :; }\nchmod() { :; }\n"
        "service_can_read() { return 0; }\nfile_mode() { echo 640; }\n"
        "ensure_key_file && ensure_key_file && echo passed\n"
    )
    result = subprocess.run(
        [bash_binary(), "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "ENV_FILE": env.as_posix(), "CHECK": check},
    )
    assert result.returncode == 0, result.stderr
    if check == "1":
        line = f"would make the key file {key_file.as_posix()} for the saved judge keys"
        assert (result.stdout, key_file.exists()) == (f"{line}\n{line}\npassed\n", False)
        return
    made = f"made the key file {key_file.as_posix()} for the saved judge keys"
    assert result.stdout == f"{made}\npassed\n", "made once, then only checked"
    assert re.fullmatch("[0-9a-f]{64}", key_file.read_text(encoding="utf-8"))


def test_the_guide_the_template_and_the_reference_agree_on_the_mail_settings() -> None:
    guide = read("docs/SETUP_GUIDE.md")
    template = read("infra/qr-llm-evals.env.example")
    reference = read("infra/ENV_REFERENCE.md")
    assert "sudo install -d -o root -g qr-llm-evals -m 0710 /etc/qr-llm-evals" in guide
    assert f"sudo chown root:qr-llm-evals {SECRET_PATH}" in guide
    assert f"sudo chmod 0640 {SECRET_PATH}" in guide
    decided = {
        "QR_EVALS_MAIL_ENABLED": "1",
        "QR_EVALS_SMTP_HOST": "smtp.resend.com",
        "QR_EVALS_SMTP_PORT": "587",
        "QR_EVALS_SMTP_USER": "resend",
        "QR_EVALS_SMTP_PASSWORD_FILE": SECRET_PATH,
        "QR_EVALS_MAIL_FROM": "evals@entropic.science",
        "QR_EVALS_ADMIN_EMAIL": "jachym@entropic.science",
    }
    for name, value in decided.items():
        # Commented out in the template: mail is switched on at the redeploy, by hand.
        assert f"\n# {name}={value}\n" in template, name
        assert f"{name}={value}" in guide, name
    row = next(line for line in reference.splitlines() if "`QR_EVALS_SMTP_PASSWORD_FILE`" in line)
    assert "0710 root:qr-llm-evals" in row and "0640 root:qr-llm-evals" in row


# ── the pilot instance ───────────────────────────────────────────────────────


def test_the_pilot_unit_runs_one_named_release_and_cannot_be_enabled() -> None:
    unit = _unit("qr-llm-evals-pilot@.service")
    assert set(unit.sections()) == {"Unit", "Service"}, "no [Install]: it never starts by itself"
    service = unit["Service"]
    release = "/opt/qr-llm-evals/releases/%i"
    assert service["WorkingDirectory"] == release
    assert service["ExecStart"] == f"{release}/.venv/bin/python -m qr_llm_evals.entrypoint"
    assert service["ExecStartPre"].startswith(
        f"{release}/.venv/bin/python -m qr_llm_evals.preflight"
    )
    assert service["User"] == service["Group"] == "qr-llm-evals"
    assert service["StateDirectory"] == "qr-llm-evals-pilot"
    text = read("infra/qr-llm-evals-pilot@.service")
    assert "EnvironmentFile=/etc/qr-llm-evals/pilot.env\n" in text
    assert f"EnvironmentFile={release}/release.env\n" in text
    # Never through the link that moves at the next deploy, and never the service's settings.
    service_lines = text.split("[Service]", 1)[1]
    assert "/current" not in service_lines and "qr-llm-evals.env" not in service_lines


def test_the_pilot_settings_are_the_services_with_four_lines_appended() -> None:
    """Audit A2-028: a hand-edited copy could keep port 8830. The guide appends the
    template to the service's file, and the later line wins."""
    from qr_llm_evals.config import load_settings

    service = read("infra/qr-llm-evals.env.example")
    pilot = read("infra/qr-llm-evals-pilot.env.example")
    env: dict[str, str] = {}
    for line in [*service.splitlines(), *pilot.splitlines()]:
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            env[name] = value
    settings = load_settings(env)
    assert (settings.bind_port, settings.data_dir) == (8831, "/var/lib/qr-llm-evals-pilot/data")
    assert settings.cors_origins == ("http://localhost:5173",)


def test_the_pilot_web_script_and_the_guide_name_the_same_two_commands() -> None:
    result = subprocess.run(
        [bash_binary(), "scripts/pilot-web.sh", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={k: v for k, v in os.environ.items() if k not in ("PILOT_PORT", "LOCAL_PORT")},
    )
    assert result.stdout.splitlines() == [
        "forward: ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 "
        "-L 8831:127.0.0.1:8831 qr",
        "web:     VITE_API_BASE=http://localhost:8831 pnpm --filter @qr-evals/web dev",
    ]
    guide = read("docs/SETUP_GUIDE.md")
    assert "`ssh -N -L 8831:127.0.0.1:8831 qr`" in guide
    assert "`VITE_API_BASE=http://localhost:8831 pnpm --filter @qr-evals/web dev`" in guide
    assert "QR_EVALS_CORS_ORIGINS=http://localhost:5173" in read(
        "infra/qr-llm-evals-pilot.env.example"
    )
    # Both processes are stopped whichever ends first.
    script = read("scripts/pilot-web.sh")
    assert "trap stop EXIT INT TERM" in script
    assert 'kill "$WEB_PID"' in script and 'kill "$SSH_PID"' in script
