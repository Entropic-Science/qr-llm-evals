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
    assert service["ExecStartPre"].endswith(" -m qr_llm_evals.preflight")
    assert service["ExecStart"].endswith(" -m qr_llm_evals.entrypoint")
    assert service["WorkingDirectory"] == "/opt/qr-llm-evals/current"
    assert service["StateDirectory"] == "qr-llm-evals"
    assert "EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env" in read(f"infra/{name}.service")


def _unit(name: str) -> configparser.ConfigParser:
    unit = configparser.ConfigParser(interpolation=None, strict=False)
    unit.optionxform = str
    unit.read_string(read(f"infra/{name}"))
    return unit


def test_backup_units_and_script() -> None:
    assert _unit("qr-llm-evals-backup.service")["Service"]["ExecStart"] == (
        "/usr/local/sbin/qr-llm-evals-backup"
    )
    timer = _unit("qr-llm-evals-backup.timer")
    assert timer["Timer"]["Persistent"] == "true"
    assert timer["Install"]["WantedBy"] == "timers.target"
    raw = (ROOT / "infra/qr-llm-evals-backup.sh").read_bytes()
    assert b"\r" not in raw
    subprocess.run([bash_binary(), "-n", "infra/qr-llm-evals-backup.sh"], cwd=ROOT, check=True)
    script = raw.decode("utf-8")
    assert "src.backup(dst)" in script  # online backup, service keeps running
    assert "integrity_check" in script
    assert "umask 077" in script
    # The only removal is the pruning of old backups inside the backup directory.
    removals = [line for line in script.splitlines() if re.search(r"\brm\s", line)]
    assert len(removals) == 1 and "xargs -r rm -f --" in removals[0]
    assert 'find "$DEST" -maxdepth 1 -type f' in script
    assert "mode=ro" in script  # the live database is opened read-only
    # Run artifacts are copied, and the copy only ever grows: no deletion on the
    # receiving side, and a file that was rewritten keeps its older version.
    assert "rsync -a --no-owner --no-group" in script
    for unsafe in ("--delete", "--remove-source-files", "--append", "--inplace"):
        assert unsafe not in script, unsafe
    assert '--backup --backup-dir="$DEST/runs/changed-$STAMP/$part"' in script
    assert '"$DATA/$part/" "$DEST/runs/$part/"' in script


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


@pytest.mark.parametrize("name", ["deploy", "rollback", "install-extras"])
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
    assert not re.search(r"\brm\s", script + rollback)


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
    assert backup.read_bytes() == (release / "infra/qr-llm-evals-backup.sh").read_bytes()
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
        re.findall(r"infra/(qr-llm-evals-[\w@.-]+\.(?:sh|service|timer|socket|path))", guide)
    )
    # The main unit is a symlink into the current release and follows it by itself.
    copied.discard("qr-llm-evals.service")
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
    assert "--exclude=tier0.jsonl --exclude=\\*.eval" in script
    assert "! -name tier0.jsonl ! -name \\*.eval" in script
    # A slim archive is named so, and cannot be taken for the full copy.
    assert "name=runs-slim" in script


def test_nightly_backup_copies_only_the_operators_files_of_the_asset_store() -> None:
    script = (ROOT / "infra/qr-llm-evals-backup.sh").read_text(encoding="utf-8")
    assert '"$ASSETS/operator/" "$DEST/assets-operator/"' in script
    # Nothing else of the asset store is copied: it is fetched again from its pinned source.
    assert set(re.findall(r"\$ASSETS/(\w+)", script)) == {"operator"}
