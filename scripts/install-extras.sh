#!/usr/bin/env bash
# Install the optional extras of a release into its environment.
#   bash scripts/install-extras.sh <python of the environment> <folder with the lock files>
# scripts/deploy.sh runs this from the new release, and .github/workflows/locks.yml runs it
# on a clean machine whenever a lock file changes. requirements.lock is installed first by
# the caller. Nothing here is installed without a pin: a package from PyPI is checked
# against the hashes of its lock file, a package from git against its commit.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: install-extras.sh <python> <lock folder>" >&2; exit 2; }
PY=$1
LOCKS=$2
fail() { echo "refusing: $*" >&2; exit 1; }

# One file per extra, each together with the runtime lock so that no shared pin can move.
for extra in analysis inspect metrics mask ifbench; do
  if [[ -f $LOCKS/requirements-$extra.lock ]]; then
    "$PY" -m pip install --require-hashes -r "$LOCKS/requirements.lock" -r "$LOCKS/requirements-$extra.lock"
  fi
done

# Packages pinned to a git commit. pip cannot check those against a hash, so each is
# installed alone and without dependencies (the lock of its extra has installed them), and
# the commit pip recorded is compared with the pin.
if [[ -f $LOCKS/requirements-git.lock ]]; then
  while read -r extra dist commit source; do
    [[ -n $extra && $extra != \#* ]] || continue
    [[ -f $LOCKS/requirements-$extra.lock ]] || continue
    [[ $source == git+https://*"@$commit"* ]] || fail "requirements-git.lock: $dist does not name $commit"
    "$PY" -m pip install --no-deps "$dist @ $source"
    "$PY" - "$dist" "$commit" <<'PYTHON' || fail "$dist was not installed from $commit"
import importlib.metadata
import json
import sys

text = importlib.metadata.distribution(sys.argv[1]).read_text("direct_url.json") or "{}"
sys.exit(0 if json.loads(text).get("vcs_info", {}).get("commit_id") == sys.argv[2] else 1)
PYTHON
  done < "$LOCKS/requirements-git.lock"
fi

# ifbench creates this folder beside its own code when it is imported, and the service
# cannot write into a release. The NLTK data itself is in the asset store (NLTK_DATA).
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
if [[ -d $SITE/ifbench ]]; then
  install -d -m 0755 "$SITE/ifbench/.nltk_data"
fi
