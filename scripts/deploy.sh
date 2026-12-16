#!/usr/bin/env bash
# Run on qr-server from a reviewed, clean checkout. No SSH or live rollout from CI.
# scripts/release.sh, on the operator's machine, brings the commit here, runs this and
# then moves the web app to the same commit.
#
#   sudo bash scripts/deploy.sh [committed-ref]   deploy (default HEAD)
#   sudo bash scripts/deploy.sh --check           say whether a deploy would be refused
#                                                 now, and change nothing
#   sudo bash scripts/deploy.sh --force [ref]     restart even while the backend is
#                                                 working on a run
#   sudo bash scripts/deploy.sh --allow-checks-change [ref]
#                                                 activate a release with other result
#                                                 checks while a run of a designed study
#                                                 is paused under the old ones
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/rollback.sh
source scripts/rollback.sh
USAGE="usage: sudo bash scripts/deploy.sh [--check | --force] [--allow-checks-change] [committed-ref]"
CHECK=0
while [[ ${1:-} == -* ]]; do
  case $1 in
    --check) CHECK=1 ;;
    --force) FORCE=1 ;;
    --allow-checks-change) ALLOW_CHECKS_CHANGE=1 ;;
    *) fail "$USAGE" ;;
  esac
  shift
done
[[ $CHECK == 0 || $FORCE == 0 ]] || fail "$USAGE"
[[ $# -le 1 && ${1:-} != -* ]] || fail "$USAGE"
# Includes staged, unstaged AND untracked files; ignored caches are not deployed.
[[ -z $(git status --porcelain --untracked-files=all) ]] || fail "dirty tree; commit first"
COMMIT=$(git rev-parse --verify --end-of-options "${1:-HEAD}^{commit}")
lock_deployment
# Mail that is switched on must be able to go out: refused before anything is built.
check_mail_secret
# The server key of the saved judge keys: made at the first deploy that names it.
ensure_key_file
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
# First look, before minutes go into building a release. The release that is running
# may be from before `preflight --runs` and unable to answer; then the look just before
# the switch decides, which asks the new release (activate, scripts/rollback.sh).
FOUND=$(working_runs "$OLD")
if [[ $FOUND == working && $FORCE != 1 ]]; then
  fail "the backend is working on the runs listed above; pause each run on its page and" \
    "wait until it says paused, or repeat with --force (docs/SETUP_GUIDE.md, section 3)"
fi
if [[ $CHECK == 1 ]]; then
  [[ -z $OLD ]] || preflight "$OLD" || fail "the preflight of the current release (above)"
  [[ $FOUND != unknown ]] || echo "Note: the release that is running cannot say whether it" \
    "is working on a run. A deploy asks the new release just before it switches."
  echo "A deploy of $COMMIT would not be refused now. Nothing was changed."
  exit 0
fi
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
# Asked as the service is: its user, its environment file, its asset store.
as_service "$RELEASE" -m qr_llm_evals.preflight --cards --quiet 2>&1 | grep -F "cards:" || true
prune_releases || echo "warning: an old release could not be removed; see $ROOT/releases" >&2
echo "Deployed $COMMIT. The shared API tunnel is not touched; no study auto-started."
