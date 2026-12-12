#!/usr/bin/env bash
# On-box rollback. Also provides deployment helpers when sourced by deploy.sh.
set -euo pipefail
ROOT=/opt/qr-llm-evals
SERVICE=qr-llm-evals.service

fail() { echo "refusing: $*" >&2; exit 1; }
lock_deployment() {
  [[ $EUID == 0 ]] || fail "run on qr-server with sudo bash"
  install -d -m 0755 "$ROOT/releases"
  exec 9>"$ROOT/deploy.lock"
  flock -n 9 || fail "another deployment/rollback holds the lock"
}
release_path() {
  local path
  path=$(readlink -f -- "$1") || return 1
  [[ $path == "$ROOT/releases/"* && -f "$path/release.env" && -x "$path/.venv/bin/python" ]] || return 1
  printf '%s\n' "$path"
}
flip() {
  # Atomic rename on the same filesystem; never move or delete research data.
  local target=$1 link=$2
  [[ ! -e "$link.next" && ! -L "$link.next" ]] || fail "stale $link.next; inspect it first"
  ln -s -- "$target" "$link.next" || return 1
  mv -Tf -- "$link.next" "$link"
}
preflight() {
  local target=$1
  systemd-run --quiet --wait --pipe --collect \
    -p User=qr-llm-evals -p Group=qr-llm-evals \
    -p "WorkingDirectory=$target" \
    -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \
    -p "EnvironmentFile=$target/release.env" \
    -p Environment=PYTHONDONTWRITEBYTECODE=1 \
    -p Environment=HOME=/var/lib/qr-llm-evals \
    -p ProtectSystem=strict -p ProtectHome=true -p PrivateTmp=true \
    -p PrivateDevices=true -p NoNewPrivileges=true \
    -p ReadWritePaths=/var/lib/qr-llm-evals \
    "$target/.venv/bin/python" -m qr_llm_evals.preflight
}
health() {
  local target=$1 expected out
  expected=$(cat "$target/DEPLOYED_COMMIT")
  for _ in {1..15}; do
    if out=$(curl --fail --silent --show-error --max-time 5 http://127.0.0.1:8830/api/health) &&
      printf '%s' "$out" | "$target/.venv/bin/python" -c \
      'import json,sys; d=json.load(sys.stdin); sys.exit(not (d.get("status")=="ok" and d.get("commit")==sys.argv[1] and d.get("engine",{}).get("reachable")))' "$expected"; then
      echo "healthy: $expected"
      return 0
    fi
    sleep 2
  done
  return 1
}
# Files the setup guide copies out of a release (docs/SETUP_GUIDE.md). A copy does not
# follow the release: after a deploy that changed one, the old copy kept running. Each is
# "mode, path in the release, installed path".
INSTALL_ROOT=${INSTALL_ROOT:-} # a prefix for the installed paths; only the tests set it
INSTALLED_COPIES=(
  "0755 infra/qr-llm-evals-backup.sh /usr/local/sbin/qr-llm-evals-backup"
  "0644 infra/qr-llm-evals-backup.service /etc/systemd/system/qr-llm-evals-backup.service"
  "0644 infra/qr-llm-evals-backup.timer /etc/systemd/system/qr-llm-evals-backup.timer"
  "0644 infra/qr-llm-evals-sandbox.socket /etc/systemd/system/qr-llm-evals-sandbox.socket"
  "0644 infra/qr-llm-evals-sandbox@.service /etc/systemd/system/qr-llm-evals-sandbox@.service"
  "0644 infra/qr-llm-evals-keys-perms.service /etc/systemd/system/qr-llm-evals-keys-perms.service"
  "0644 infra/qr-llm-evals-keys-perms.path /etc/systemd/system/qr-llm-evals-keys-perms.path"
)
refresh_installed() {
  # Install again every copy that differs from the release now active. Only a file that
  # is installed is touched: what the operator did not set up stays absent, and a symlink
  # follows the release by itself.
  local release=$1 entry mode src dst unit
  local -a changed=()
  for entry in "${INSTALLED_COPIES[@]}"; do
    read -r mode src dst <<<"$entry"
    dst="$INSTALL_ROOT$dst"
    [[ -f $dst && ! -L $dst && -f $release/$src ]] || continue
    if cmp -s -- "$release/$src" "$dst"; then continue; fi
    install -o root -g root -m "$mode" -- "$release/$src" "$dst" || return 1
    echo "refreshed $dst"
    changed+=("$dst")
  done
  [[ ${#changed[@]} -gt 0 ]] || return 0
  systemctl daemon-reload || return 1
  # A socket, timer or path unit that is running keeps its old settings until restarted.
  # A service of these is started per connection or per event and reads the new file.
  for dst in "${changed[@]}"; do
    unit=${dst##*/}
    case $unit in
      *.socket | *.timer | *.path)
        if systemctl is-active --quiet "$unit"; then systemctl restart "$unit" || return 1; fi
        ;;
    esac
  done
}
activate() {
  local target=$1 old=$2
  preflight "$target" || return 1
  flip "$target" "$ROOT/current" || return 1
  if systemctl daemon-reload && systemctl restart "$SERVICE" && health "$target"; then
    if [[ -n $old ]]; then flip "$old" "$ROOT/previous" || return 1; fi
    # After the release is healthy, so a failed activation changes nothing outside it.
    # A rollback comes through here too, and the copies follow it back.
    refresh_installed "$target" ||
      echo "WARNING: an installed copy (backup script, sandbox or key units) could not be" \
        "refreshed; install it by hand from $target/infra (docs/SETUP_GUIDE.md)" >&2
    return 0
  fi
  echo "Activation failed; retaining releases and restoring previous service" >&2
  if [[ -n $old ]]; then
    if ! flip "$old" "$ROOT/current"; then
      echo "RESTORE FAILED: cannot restore current symlink; inspect manually" >&2
      return 1
    fi
    systemctl daemon-reload
    if ! systemctl restart "$SERVICE" || ! health "$old"; then
      echo "RESTORE FAILED: inspect journalctl -u $SERVICE; data untouched" >&2
    fi
  else
    systemctl stop "$SERVICE" || true
    echo "First deployment failed; service stopped, candidate retained for inspection" >&2
  fi
  return 1
}
main() {
  [[ $# == 0 ]] || fail "usage: sudo bash scripts/rollback.sh"
  lock_deployment
  local old target
  old=$(release_path "$ROOT/current") || fail "current release invalid"
  target=$(release_path "$ROOT/previous") || fail "no valid previous release"
  [[ $old != "$target" ]] || fail "previous equals current"
  activate "$target" "$old"
}
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
