#!/usr/bin/env bash
# On-box rollback. Also provides deployment helpers when sourced by deploy.sh.
set -euo pipefail
ROOT=/opt/qr-llm-evals
SERVICE=qr-llm-evals.service
FORCE=${FORCE:-0} # 1: restart even while the backend is working on a run (--force)
# 1: activate a release whose result checks would refuse to resume a paused run of a
# designed or conditioned study (--allow-checks-change)
ALLOW_CHECKS_CHANGE=${ALLOW_CHECKS_CHANGE:-0}
KEEP_RELEASES=5   # besides current and previous; see prune_releases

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
as_service() {
  # Python of a release, as the service user under the unit's environment and limits:
  # as_service <release> <arguments of python>. Its exit status is the command's.
  local target=$1
  shift
  systemd-run --quiet --wait --pipe --collect \
    -p User=qr-llm-evals -p Group=qr-llm-evals \
    -p "WorkingDirectory=$target" \
    -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \
    -p "EnvironmentFile=$target/release.env" \
    -p Environment=PYTHONUTF8=1 \
    -p Environment=PYTHONDONTWRITEBYTECODE=1 \
    -p Environment=HOME=/var/lib/qr-llm-evals \
    -p ProtectSystem=strict -p ProtectHome=true -p PrivateTmp=true \
    -p PrivateDevices=true -p NoNewPrivileges=true \
    -p ReadWritePaths=/var/lib/qr-llm-evals \
    "$target/.venv/bin/python" "$@"
}
# The harness's settings. Read one setting at a time; no value but a path is ever printed.
ENV_FILE=${ENV_FILE:-/etc/qr-llm-evals/qr-llm-evals.env}
env_setting() {
  # The last value of setting $1 in the env file, without surrounding quotes.
  sed -n "s/^$1=//p" "$ENV_FILE" 2>/dev/null | tail -n 1 |
    sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}
service_can_read() { runuser -u qr-llm-evals -- test -r "$1"; }
file_mode() { stat -c %a -- "$1"; }
check_mail_secret() {
  # With mail on, the service user must read the relay password's file and nobody else
  # may: the folder 0710 root:qr-llm-evals (pass through, not list), the file 0640
  # root:qr-llm-evals. Its mode is looked at, never its content (docs/SETUP_GUIDE.md,
  # "Notices by mail and the box watchdog"). The release's preflight says the same.
  local enabled file mode fix
  enabled=$(env_setting QR_EVALS_MAIL_ENABLED | tr '[:upper:]' '[:lower:]')
  [[ $enabled =~ ^(1|true|yes|on)$ ]] || return 0
  file=$(env_setting QR_EVALS_SMTP_PASSWORD_FILE)
  [[ -n $file ]] || fail "QR_EVALS_MAIL_ENABLED=1 needs QR_EVALS_SMTP_PASSWORD_FILE in $ENV_FILE"
  fix="sudo install -d -o root -g qr-llm-evals -m 0710 /etc/qr-llm-evals;"
  fix+=" sudo chown root:qr-llm-evals $file && sudo chmod 0640 $file"
  service_can_read "$file" || fail "the service user qr-llm-evals cannot read the mail" \
    "password file $file; its folder must be 0710 and the file 0640, root:qr-llm-evals: $fix"
  mode=$(file_mode "$file")
  (( (8#$mode & 8#004) == 0 )) || fail "the mail password file $file is readable by" \
    "everyone (mode $mode): $fix"
}
ensure_key_file() {
  # The server key the saved judge keys of the accounts are encrypted with
  # (QR_EVALS_KEY_ENCRYPTION_FILE): made once, 64 hex characters, 0640 root:qr-llm-evals
  # in the folder of the mail password; then checked like that file. Unset, the web app
  # offers no saved key. The key is never printed (docs/SETUP_GUIDE.md, "Saved judge keys").
  local file mode fix
  file=$(env_setting QR_EVALS_KEY_ENCRYPTION_FILE)
  [[ -n $file ]] || return 0
  fix="sudo chown root:qr-llm-evals $file && sudo chmod 0640 $file"
  if [[ ! -e $file ]]; then
    if [[ ${CHECK:-0} == 1 ]]; then
      echo "would make the key file $file for the saved judge keys"
      return 0
    fi
    install -d -o root -g qr-llm-evals -m 0710 -- "$(dirname -- "$file")" &&
      (umask 077 && head -c 32 /dev/urandom | od -An -v -tx1 | tr -d ' 
' > "$file") &&
      chown root:qr-llm-evals -- "$file" && chmod 0640 -- "$file" ||
      fail "could not make the key file $file"
    echo "made the key file $file for the saved judge keys"
  fi
  service_can_read "$file" || fail "the service user qr-llm-evals cannot read the key"     "file $file; its folder must be 0710 and the file 0640, root:qr-llm-evals: $fix"
  mode=$(file_mode "$file")
  (( (8#$mode & 8#004) == 0 )) || fail "the key file $file is readable by everyone"     "(mode $mode): $fix"
}
# Strict: a warning (the engine does not answer) refuses too. The unit's own start is
# the one place that lets a warning pass (infra/qr-llm-evals.service).
preflight() { as_service "$1" -m qr_llm_evals.preflight; }
working_runs() {
  # Prints "none", "working" or "unknown": whether a restart of the service would
  # interrupt a run. Each release named is asked in turn until one can answer; a release
  # from before `preflight --runs` cannot, and says nothing on standard output.
  local release out status
  if ! systemctl is-active --quiet "$SERVICE"; then
    echo none # no backend, so no run that a restart could interrupt
    return 0
  fi
  for release in "$@"; do
    [[ -n $release ]] || continue
    status=0
    out=$(as_service "$release" -m qr_llm_evals.preflight --runs) || status=$?
    if [[ $status == 0 && $out == *"qr-llm-evals runs: none"* ]]; then
      echo none
      return 0
    fi
    if [[ $status == 3 ]]; then
      echo working
      return 0
    fi
  done
  echo unknown
}
guard_runs() {
  # A restart cuts the replies in flight and takes the keys a run was given with it.
  # Refuse it while the backend is working on a run, unless the operator forced it.
  local found
  found=$(working_runs "$@")
  [[ $found != none ]] || return 0
  if [[ $found == working ]]; then
    echo "The backend is working on the runs listed above." >&2
  else
    echo "Cannot tell whether the backend is working on a run: no release answered." >&2
  fi
  if [[ $FORCE == 1 ]]; then
    echo "--force: restarting anyway. A run that is interrupted waits for its host." >&2
    return 0
  fi
  echo "refusing: pause each run on its page, wait until it says paused, and repeat;" \
    "or repeat with --force (docs/SETUP_GUIDE.md, section 3)" >&2
  return 1
}
guard_checks() {
  # A run of a designed or conditioned study that is paused under one version of the
  # result checks is not resumed under another (Orchestrator.start_refusals): the new
  # release would leave it unfinishable. Asked of the release that is about to run; a
  # release from before `preflight --checks` does not answer and is let through.
  local status=0 out
  out=$(as_service "$1" -m qr_llm_evals.preflight --checks) || status=$?
  [[ $status == 4 ]] || return 0
  echo "$out" >&2
  if [[ $ALLOW_CHECKS_CHANGE == 1 ]]; then
    echo "--allow-checks-change: activating anyway. The runs listed above can no longer"       "be resumed on this release." >&2
    return 0
  fi
  echo "refusing: the runs listed above were started under other result checks and this"     "release would refuse to resume them. Let them finish first, or repeat with"     "--allow-checks-change (docs/SETUP_GUIDE.md, section 3)" >&2
  return 1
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
  "0755 infra/qr-llm-evals-backup.py /usr/local/sbin/qr-llm-evals-backup"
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
release_in_use() {
  # Whether a process still runs from a release: its working directory is there, or it
  # has a file of the release mapped (the compiled modules of its environment).
  local release=$1 entry cwd
  for entry in /proc/[0-9]*/cwd; do
    cwd=$(readlink -- "$entry" 2>/dev/null) || continue # the process has ended
    [[ $cwd != "$release" && $cwd != "$release"/* ]] || return 0
  done
  # grep fails on a process that ended meanwhile; only a match counts.
  if grep -q -s -F -- "$release/" /proc/[0-9]*/maps; then return 0; fi
  return 1
}
prune_releases() {
  # A release is code and an environment that a deploy builds again from its commit; no
  # run data is inside one (the data root is elsewhere). Keep current, previous and the
  # newest $KEEP_RELEASES, and never remove a release a process still runs from.
  local current previous name path
  current=$(readlink -f -- "$ROOT/current") || return 0
  previous=$(readlink -f -- "$ROOT/previous" 2>/dev/null) || previous=
  while IFS= read -r name; do
    # Resolved like the two links, so that the comparison holds on any path to $ROOT.
    path=$(readlink -f -- "$ROOT/releases/$name") || continue
    [[ $path != "$current" && $path != "$previous" ]] || continue
    if release_in_use "$path"; then
      echo "kept old release $name: a process still runs from it"
      continue
    fi
    rm -rf --one-file-system -- "$path" || return 1
    echo "removed old release $name"
  done < <(find "$ROOT/releases" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' |
    grep -E '^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}$' | sort -r | tail -n +$((KEEP_RELEASES + 1)))
}
activate() {
  local target=$1 old=$2
  preflight "$target" || return 1
  # Asked last, just before the switch: a run may have been started since the first look.
  guard_runs "$target" "$old" || return 1
  guard_checks "$target" || return 1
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
  while (($#)); do
    case $1 in
      --force) FORCE=1 ;;
      --allow-checks-change) ALLOW_CHECKS_CHANGE=1 ;;
      *) fail "usage: sudo bash scripts/rollback.sh [--force] [--allow-checks-change]" ;;
    esac
    shift
  done
  lock_deployment
  local old target
  old=$(release_path "$ROOT/current") || fail "current release invalid"
  target=$(release_path "$ROOT/previous") || fail "no valid previous release"
  [[ $old != "$target" ]] || fail "previous equals current"
  activate "$target" "$old"
}
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
