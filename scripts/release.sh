#!/usr/bin/env bash
# One release: the backend on the box and the web app move to the same commit.
#
# Run on the operator's machine, in a checkout that can push to GitHub and `ssh qr`.
# The box holds no GitHub credential, so the commit is carried to it as a git bundle.
#
#   bash scripts/release.sh [ref]        release a pushed commit (default: main of the remote)
#   bash scripts/release.sh --rollback   back to the previous release on the box
#   bash scripts/release.sh --web        only move the web app to the commit the box runs
#
#   --force     with a release or a rollback: restart the backend even while it is
#               working on a run (scripts/deploy.sh refuses that otherwise)
#   --allow-checks-change   with a release or a rollback: activate it although a paused
#               run of a designed study was started under other result checks, which
#               the release would refuse to resume (scripts/deploy.sh refuses otherwise)
#   --dry-run   print each command that would change something, and run none of them
#
# The web app is built by Cloudflare from the branch `release` (docs/SETUP_GUIDE.md,
# section 5). Nothing but this script moves that branch, and it moves it only after the
# box has answered with its commit, so the web app is never ahead of the backend.
# Set QR_BOX for another ssh host name than "qr" and QR_REMOTE for another remote than
# "origin".
set -euo pipefail
BOX=${QR_BOX:-qr}
REMOTE=${QR_REMOTE:-origin}
BRANCH=release
CHECKOUT=/srv/qr-llm-evals
CARRY=refs/qr-release/carry # a name for the commit inside the bundle; removed again
DRY=0
USAGE="usage: bash scripts/release.sh [--force] [--allow-checks-change] [--dry-run] [ref | --rollback | --web]"

fail() {
  echo "refusing: $*" >&2
  exit 1
}
run() {
  # A step that changes the box or the release branch.
  if [[ $DRY == 1 ]]; then
    echo "would run: $*"
  else
    "$@"
  fi
}
box_commit() {
  # The commit of the release that is current on the box, as the deploy recorded it.
  local commit
  commit=$(ssh "$BOX" "cat /opt/qr-llm-evals/current/DEPLOYED_COMMIT") ||
    fail "cannot read the commit of the box's current release"
  [[ $commit =~ ^[0-9a-f]{40}$ ]] || fail "the box did not name a commit"
  printf '%s\n' "$commit"
}
carry() {
  # Bring a commit into the box's checkout and check it out there.
  local commit=$1 bundle
  bundle=/tmp/qr-llm-evals-${commit:0:12}.bundle
  if [[ $DRY == 1 ]]; then
    echo "would run: git bundle create - <$commit> | ssh $BOX 'cat > $bundle'"
  else
    git update-ref "$CARRY" "$commit"
    git bundle create - "$CARRY" | ssh "$BOX" "umask 077 && cat > $bundle"
    git update-ref -d "$CARRY"
  fi
  run ssh "$BOX" "sudo git -C $CHECKOUT fetch --quiet $bundle $CARRY \
&& sudo git -C $CHECKOUT checkout --quiet --detach $commit && rm -f -- $bundle"
}
move_web() {
  # The release branch follows the box. A rollback moves it backwards, hence the plus.
  local commit=$1
  git cat-file -e "$commit^{commit}" 2>/dev/null || git fetch --quiet "$REMOTE" || true
  git cat-file -e "$commit^{commit}" 2>/dev/null ||
    fail "the box runs $commit, which this checkout does not have; fetch it and use --web"
  run git push "$REMOTE" "+$commit:refs/heads/$BRANCH"
  echo "Web app: Cloudflare builds the branch $BRANCH at ${commit:0:12}; see the Worker's" \
    "Deployments tab."
}
main() {
  local mode=release force='' checks='' ref='' commit at
  while (($#)); do
    case $1 in
      --rollback) mode=rollback ;;
      --web) mode=web ;;
      --force) force=--force ;;
      --allow-checks-change) checks=--allow-checks-change ;;
      --dry-run) DRY=1 ;;
      -*) fail "$USAGE" ;;
      *)
        [[ -z $ref ]] || fail "$USAGE"
        ref=$1
        ;;
    esac
    shift
  done
  [[ $mode == release || -z $ref ]] || fail "$USAGE"
  cd "$(git rev-parse --show-toplevel)"
  case $mode in
    release)
      git fetch --quiet "$REMOTE"
      commit=$(git rev-parse --verify --quiet --end-of-options "${ref:-$REMOTE/main}^{commit}") ||
        fail "${ref:-$REMOTE/main} names no commit"
      # Cloudflare builds the web app from GitHub, so the commit must be there.
      [[ -n $(git branch --remotes --list "$REMOTE/*" --contains "$commit") ]] ||
        fail "$commit is on no branch of $REMOTE; push it first"
      carry "$commit"
      run ssh "$BOX" "cd $CHECKOUT && sudo bash scripts/deploy.sh${force:+ $force}${checks:+ $checks} HEAD"
      if [[ $DRY == 1 ]]; then
        at=$commit
      else
        at=$(box_commit)
        [[ $at == "$commit" ]] ||
          fail "the box runs $at and not $commit; the web app was not moved"
      fi
      ;;
    rollback)
      run ssh "$BOX" "cd $CHECKOUT && sudo bash scripts/rollback.sh${force:+ $force}${checks:+ $checks}"
      at=$(box_commit)
      [[ $DRY != 1 ]] || echo "(the box would then run its previous release, not $at)"
      ;;
    web) at=$(box_commit) ;;
  esac
  move_web "$at"
}
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
