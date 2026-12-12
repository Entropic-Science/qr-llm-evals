# Deployment assets

The operator runbook is `.\docs\SETUP_GUIDE.md`; architecture is
`.\docs\DESIGN.md`; all backend settings are in `.\infra\ENV_REFERENCE.md`.
This directory configures **only the harness**, never the shared engine or QRNG.

- **API unit**: `.\infra\qr-llm-evals.service`, dedicated `qr-llm-evals` user,
  one process on `127.0.0.1:8830`, preflight before binding, strict filesystem
  sandbox with writable state under `/var/lib/qr-llm-evals`.
- **Tunnel**: none here. `evals-api.entropic.science` is a second public
  hostname on qr-llm-api's existing tunnel (`qr-llm-api-cloudflared.service`),
  pointing at `http://127.0.0.1:8830`. The harness ships no connector and
  holds no tunnel token.
- **Example**: `.\infra\qr-llm-evals.env.example` contains placeholders, not
  secrets.
- **Backup**: `.\infra\qr-llm-evals-backup.py` with its `.service` and
  `.timer` copies `accounts.sqlite` (online backup, integrity-checked), both
  `/etc` configuration directories and the run artifacts of the service and
  of a pilot instance to `/var/backups/qr-llm-evals` every night. It is one
  Python file that needs only the standard library, runs as root, and removes
  old accounts and `etc` files only: never live data, and nothing of the copy
  of the run artifacts. Each part runs even when another failed.
- **Box watchdog**: `.\infra\qr-llm-evals-watch.service` and `.timer` run
  `python -m qr_llm_evals.notify watch` every two minutes as the service
  user. One pass looks at the harness, the engine, the engine's entropy
  check, the configured units and the data disk, and mails the operator once
  when a problem begins and once when it is over. It only reads and reports.
  `.\scripts\deploy.sh` installs both as links through `current`.
- **Keys-file access**: `.\infra\qr-llm-evals-keys-perms.path` and
  `.service` restore the harness group's read access to qr-llm-api's keys
  file each time that file is replaced.
- **Sandbox**: `.\infra\qr-llm-evals-sandbox.socket` and
  `qr-llm-evals-sandbox@.service` run the programs that the `livecodebench`
  eval scores, one job per connection, under a throwaway user without network
  or access to the harness's data. The harness only connects to the socket.
  Install and check them as `.\docs\SETUP_GUIDE.md` section 1 says.
- **Release scripts**: `.\scripts\deploy.sh` and `.\scripts\rollback.sh` run
  on the Linux box as root from a reviewed checkout. Deploy refuses all
  non-ignored dirty files, archives a commit, creates a fresh venv from hashed
  runtime pins, preflights as the service user, switches the release symlink,
  restarts, and verifies exact commit plus healthy engine. Failure restores
  the old release. Both refuse while the backend is working on a run, unless
  they are given `--force`. Neither deletes research artifacts; a deploy
  removes old releases beyond `current`, `previous` and the newest five, and
  never one that a process still runs from.
- **Release**: `.\scripts\release.sh` runs on the operator's machine. It
  carries a pushed commit to the box as a git bundle, runs the deploy there,
  and then moves the branch `release`, from which Cloudflare builds the web
  app, to the commit the box runs. Backend and web app move together.

## Release layout and operational limits

`/opt/qr-llm-evals/releases/<UTC>-<commit>/` is root-owned and not writable by
service users. `current` and `previous` are symlinks there. The data root is
outside all releases. A single `flock` serializes deploy and rollback.
The API unit in `/etc/systemd/system` links through `current`, so application
and unit definition roll back together. The backup and keys-file units are
copied instead, so they keep working whatever release is current. The tunnel belongs to qr-llm-api: restarting
or redeploying the harness never touches it, but restarting that tunnel takes
both `api.entropic.science` and `evals-api.entropic.science` down together.

Preflight and health must return success, including engine availability. Unlike
the unit's own start, deployment treats preflight exit 1 (engine
warning) as refusal, not permission to launch studies. Health is polled at most
15 times, each request bounded to 5 seconds, with 2-second pauses.

The unit starts with `preflight --warnings-ok`: an engine that is still
loading after a reboot does not keep the API down, and a fatal check still
does. A start that is refused is tried again without a limit, at intervals
that grow from 5 seconds to 5 minutes.

The runtime lock is for Linux/Python 3.11, not a Windows dependency lock.
`.\scripts\install-extras.sh` then installs the lock file of every optional
package group, each with hashes and together with the runtime lock:
`requirements-analysis.lock` (matplotlib and statsmodels, for the analysis
figures), `requirements-mask.lock` (pyarrow, for the Parquet files of the
`mask_beliefs` and `mask` evals), `requirements-inspect.lock` (Inspect AI),
`requirements-metrics.lock` (CPU torch, transformers, sentence-transformers)
and `requirements-ifbench.lock`. Three packages come from a git commit, which
pip cannot check against a hash: inspect-evals, the IFBench verifier and
model_equality_testing. They are listed in `requirements-git.lock`, installed
one by one with `--no-deps`, and the deploy stops when the commit pip recorded
is not the one listed. `docs/SETUP_GUIDE.md` ("The optional packages") says how
the files are generated. A package being installed does not mean every
selected card can run: the datasets and checkpoints are in the asset store,
which a deploy does not fill. Package build
is an editable install with `--no-deps`; build isolation may download build
requirements from `.\pyproject.toml`. Pin build tooling too before claiming a
fully offline/reproducible deployment.

Keep at least the previous compatible release and a verified backup. Rollback
is code rollback, **not database downgrade**; rehearse schema compatibility on
an offline copy before switching versions. Stop at a generation boundary before
maintenance. No script starts/resumes a supervised session or changes engine
settings. Never use a release-cleanup command on the data directory.
