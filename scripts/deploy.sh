#!/usr/bin/env bash
# Run on qr-server from a reviewed, clean checkout. No SSH or live rollout from CI.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/rollback.sh
source scripts/rollback.sh
[[ $# -le 1 ]] || fail "usage: sudo bash scripts/deploy.sh [committed-ref]"
# Includes staged, unstaged AND untracked files; ignored caches are not deployed.
[[ -z $(git status --porcelain --untracked-files=all) ]] || fail "dirty tree; commit first"
COMMIT=$(git rev-parse --verify --end-of-options "${1:-HEAD}^{commit}")
lock_deployment
umask 022 # release must be readable/traversable by the unprivileged service
OLD=
if [[ -L $ROOT/current ]]; then
  OLD=$(release_path "$ROOT/current") || fail "current release invalid"
elif [[ -e $ROOT/current ]]; then
  fail "current must be a symlink"
fi
unit=qr-llm-evals.service
[[ $(readlink "/etc/systemd/system/$unit") == "$ROOT/current/infra/$unit" ]] || \
  fail "install documented unit symlink first: $unit"
RELEASE="$ROOT/releases/$(date -u +%Y%m%dT%H%M%SZ)-${COMMIT:0:12}"
mkdir -m 0755 "$RELEASE" # never overwrite an existing release
# Only tracked bytes from the selected immutable commit; no working-tree copy.
git archive --format=tar "$COMMIT" | tar -x --no-same-owner -C "$RELEASE"
printf '%s\n' "$COMMIT" > "$RELEASE/DEPLOYED_COMMIT"
printf 'QR_EVALS_COMMIT=%s\nPYTHONPATH=%s/backend/src\n' "$COMMIT" "$RELEASE" > "$RELEASE/release.env"
python3.11 -m venv "$RELEASE/.venv"
"$RELEASE/.venv/bin/python" -m pip install --require-hashes -r "$RELEASE/requirements.lock"
# The extras whose lock file the release carries, and the packages pinned to a git commit.
bash "$RELEASE/scripts/install-extras.sh" "$RELEASE/.venv/bin/python" "$RELEASE"
# Import from the archive, keeping registry/config paths beside the source.
"$RELEASE/.venv/bin/python" -m pip install --no-deps -e "$RELEASE"
"$RELEASE/.venv/bin/python" -m pip check
chmod -R go-w "$RELEASE"
activate "$RELEASE" "$OLD"
# The box watchdog. Its unit and timer are links through `current`, like the API unit,
# so they move with every release and need no reinstall. It only reads and reports.
for watch_unit in qr-llm-evals-watch.service qr-llm-evals-watch.timer; do
  [[ -e /etc/systemd/system/$watch_unit || -L /etc/systemd/system/$watch_unit ]] || \
    ln -s -- "$ROOT/current/infra/$watch_unit" "/etc/systemd/system/$watch_unit"
done
systemctl daemon-reload
systemctl enable --now qr-llm-evals-watch.timer || \
  echo "warning: the box watchdog timer could not be started; see docs/SETUP_GUIDE.md" >&2
# What the evals of the registry need on this machine and do not find (asset store,
# optional packages, sandbox). A warning: the service runs every other eval without them.
env PYTHONPATH="$RELEASE/backend/src" "$RELEASE/.venv/bin/python" -m qr_llm_evals.preflight --cards --quiet 2>&1 \
  | grep -F "cards:" || true
echo "Deployed $COMMIT. The shared API tunnel is not touched; no study auto-started."
