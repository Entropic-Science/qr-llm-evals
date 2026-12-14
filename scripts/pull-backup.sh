#!/usr/bin/env bash
# Pull the qr-llm-evals backups from the box to this machine.
#
# A backup that stays on the box does not survive losing the box. This script
# copies it off: run it from the folder that should hold the copies, on a
# machine that can `ssh qr`.
#
#   bash pull-backup.sh            # newest accounts database and config archive
#   bash pull-backup.sh --runs     # also the run artifacts (the paid-for study data)
#   bash pull-backup.sh --fresh    # take a new backup on the box first
#   bash pull-backup.sh --runs --study <study_id>   # the runs of one study only
#   bash pull-backup.sh --runs --slim               # without token records and Inspect logs
#   bash pull-backup.sh --pilot                     # the runs of the pilot instance instead
#
# --slim leaves out the token records (tier0.jsonl.zst, and tier0.jsonl of a run made
# before December 2026) and every *.eval, which are most of the bytes. The
# archive is then named runs-slim-…, and it is not a full backup: the outcomes computed
# from the token records cannot be reproduced from it. Options combine. Set QR_BOX to use another ssh host name than "qr".
#
# What lands here:
#   accounts-<UTC>.sqlite, etc-<UTC>.tgz   checked against the box's SHA-256
#   runs-<UTC>.tar.gz                      the box's copy of every run, checked by
#                                          reading the archive back and counting files
#                                          (runs-slim-…, and …-<study_id>-… with --study;
#                                          runs-pilot-… with --pilot)
#
# The copies hold password hashes, key digests, the tunnel token and study
# data. Keep them private and out of any repository. Nothing is ever removed on
# the box; a download that fails its check is removed here and the script stops.
set -euo pipefail
umask 077 # the archives hold the mail password and the key digests
BOX=${QR_BOX:-qr}
REMOTE=/var/backups/qr-llm-evals
fresh=0
runs=0
slim=0
study=
folder=runs # the copy of the service's data root; runs-pilot is the pilot instance's
while (( $# )); do
  case $1 in
    --fresh) fresh=1 ;;
    --runs) runs=1 ;;
    --slim) slim=1; runs=1 ;;
    --pilot) folder=runs-pilot; runs=1 ;;
    --study)
      study=${2:-}; runs=1
      # The id is put into a command on the box, so only the characters of a study id pass.
      [[ $study =~ ^[A-Za-z0-9._-]+$ && $study != .* ]] || { echo "--study needs a study id" >&2; exit 2; }
      shift ;;
    *) echo "unknown option: $1 (use --fresh, --runs, --slim, --pilot, --study <study_id>)" >&2; exit 2 ;;
  esac
  shift
done

if (( fresh )); then ssh "$BOX" 'sudo systemctl start qr-llm-evals-backup.service'; fi

for link in accounts-latest.sqlite etc-latest.tgz; do
  f=$(ssh "$BOX" "sudo readlink $REMOTE/$link")
  ssh "$BOX" "sudo cat $REMOTE/$f" > "$f.part"
  want=$(ssh "$BOX" "sudo sha256sum $REMOTE/$f" | cut -d' ' -f1)
  got=$(sha256sum "$f.part" | cut -d' ' -f1)
  [[ $want == "$got" ]] || { rm -f -- "$f.part"; echo "checksum mismatch: $f" >&2; exit 1; }
  mv -f -- "$f.part" "$f"
  echo "ok  $f"
done

if (( runs )); then
  if ! ssh "$BOX" "sudo test -d $REMOTE/$folder/studies"; then
    echo "no run artifacts are backed up on the box yet ($REMOTE/$folder/studies is missing)" >&2
    exit 1
  fi
  what=studies
  name=$folder
  if [[ -n $study ]]; then
    what=studies/$study
    if ! ssh "$BOX" "sudo test -d $REMOTE/$folder/$what"; then
      echo "study $study is not in the box's backup ($REMOTE/$folder/$what is missing)" >&2
      exit 1
    fi
  fi
  skip_find=
  skip_tar=
  if (( slim )); then
    name=$folder-slim
    skip_find='! -name tier0.jsonl ! -name tier0.jsonl.zst ! -name \*.eval'
    skip_tar='--exclude=tier0.jsonl --exclude=tier0.jsonl.zst --exclude=\*.eval'
  fi
  out="$name${study:+-$study}-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
  # Count first: a run that is generating may add files while the archive is
  # read, so the archive must hold at least this many, never fewer.
  want=$(ssh "$BOX" "sudo find $REMOTE/$folder/$what -type f $skip_find | wc -l")
  ssh "$BOX" "sudo tar -C $REMOTE/$folder $skip_tar -czf - $what" > "$out.part"
  got=$(tar -tzf "$out.part" | grep -vc '/$' || true)
  if (( got < want )); then
    rm -f -- "$out.part"
    echo "run archive is incomplete: $got files, the box has $want" >&2
    exit 1
  fi
  mv -f -- "$out.part" "$out"
  echo "ok  $out ($got files, $(du -h "$out" | cut -f1))"
fi
