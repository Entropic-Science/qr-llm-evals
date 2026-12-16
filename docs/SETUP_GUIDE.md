# Operator setup guide

Scope: Linux `qr-server`, Python 3.11, static frontend on Cloudflare Workers, and a
public hostname on qr-llm-api's existing tunnel to `127.0.0.1:8830`. This is a runbook, **not evidence
that a live deployment or pilot has passed**. Read `.\docs\DESIGN.md`,
`.\docs\API.md`, `.\docs\PRIVACY.md`, and `.\infra\ENV_REFERENCE.md` first.
Never paste bearer keys, tunnel tokens, or participant data into a PR or journal.

## 1. Prerequisites and checkout

1. Coordinate a maintenance window with the shared engine operator. The harness
   consumes `qr-sampler-vllm.service` at `127.0.0.1:8000` and Qbert0G indirectly;
   it neither installs nor restarts either service. The edge at `:8820` is used
   only for optional launch-key probes, not the pinned study generation path.
2. Install Python 3.11 with venv support, Git, Bash, curl, util-linux (`flock`),
   and systemd using the box's approved package sources. Run
   `python3.11 --version`. The harness runs no cloudflared of its own; it needs
   `qr-llm-api-cloudflared.service` (qr-llm-api's tunnel) to be running.
3. Put a checkout of `Entropic-Science/qr-llm-evals` at `/srv/qr-llm-evals`.
   The repository is private. If the box has GitHub credentials, clone it:

```bash
sudo git clone https://github.com/Entropic-Science/qr-llm-evals.git /srv/qr-llm-evals
cd /srv/qr-llm-evals
sudo git status --short
```

   If it has none (the production box does not), carry the commits over SSH as
   a git bundle from a machine that has the repository. No credential is stored
   on the box this way:

```bash
# On the machine with the repository, on an up-to-date main:
git bundle create evals.bundle main
scp evals.bundle qr:/tmp/evals.bundle
# On the box, first time:
sudo git clone -b main /tmp/evals.bundle /srv/qr-llm-evals
```

   Every later update is carried the same way by `scripts/release.sh`, which
   you run on your own machine (section 3, "Later releases").

Use a root-owned, reviewed checkout when executing deployment as root; do not
allow an untrusted user to replace the scripts between review and execution.
Run the one-command gate on the intended commit before approving deployment:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev,analysis]'
pnpm install --frozen-lockfile
python scripts/check.py
```

Node 24 and the exact pnpm version in `.\package.json` are required for the web
gate. Linux runtime pins live in `.\requirements.lock`. The existing optional
extras are not covered by that lock: preparing reviewed, Linux-compatible
hashed extra locks and frozen CPU model/dataset caches is a **full-study release
prerequisite**, not something to improvise on a running release. The deployer
consumes committed extra locks when supplied (see `.\infra\README.md`). Inspect
and metrics dependencies can be large; classifiers must remain CPU-only and
must not contend for the serving GPUs. Validate selected card/scorer imports
and run a scored pilot before promising full-suite support.

What each eval needs before a run can generate, score and analyse it (its
dataset file with revision, SHA-256, size and licence, its optional packages,
checkpoints and services, and the eval it must be paired with) is listed in
`.\docs\EVAL_REQUIREMENTS.md`.

### The asset store

Seventeen evals read their prompts from a dataset file that is not in the
repository, and three scorers load a model checkpoint. A run reads all of
them from the **asset store** on the box and never downloads: a file that is
missing or that differs from its SHA-256 raises an error that names the asset
when the run builds that eval's prompts. `.\config\assets.yaml` is the
catalogue of every file with its URL, revision, SHA-256 and size.

The store lives outside the data root, so the backups stay small, and it
survives a deploy. Create it once, as root:

```bash
sudo install -d -o root -g root -m 0755 /var/lib/qr-llm-evals-assets
```

It is owned by root and readable by everyone. The service only reads it
(`ReadOnlyPaths=` in the unit), and the sandbox of `livecodebench` cannot see
it. Set `QR_EVALS_ASSETS_DIR=/var/lib/qr-llm-evals-assets` in
`/etc/qr-llm-evals/qr-llm-evals.env` (it is the default).

Fetch and check the assets as root, with the release's interpreter:

```bash
cd /opt/qr-llm-evals/current
sudo env PYTHONPATH=backend/src .venv/bin/python -m qr_llm_evals.assets fetch
sudo env PYTHONPATH=backend/src .venv/bin/python -m qr_llm_evals.assets verify
```

`fetch` is the only command of the harness that downloads. It needs outbound
HTTPS to `huggingface.co`, `raw.githubusercontent.com` and
`openaipublic.blob.core.windows.net`, continues a partial file, tries a failed
download five times, and stores a file only when its size and SHA-256 are the
catalogue's. Name ids to fetch some assets only (`fetch aime2026 xstest`);
`list` prints every id with its state. The dataset files come to 161 MB and the
three checkpoints to 2.4 GB: a checkpoint is stored in the one format the
harness loads (PyTorch, `model.safetensors` where the repository has it), not
in the ONNX, OpenVINO, TensorFlow and Flax copies the repositories also
publish. A store filled by a release before 12 December 2026 holds those
copies too, 8.4 GB in all; nothing reads them, and `verify` still expects the
files it recorded then. Fetching a checkpoint uses `huggingface_hub` and
fetching the four NLTK resources uses `nltk`; both are in the release's
environment (`requirements-metrics.lock`, `requirements-ifbench.lock`).

`verify` reads every stored file again and exits 1 when one is missing or
differs. Run it after a deploy and fetch again only when it reports
something: a new release may add an entry to the catalogue. The nightly backup
does not include the store, because `fetch` can rebuild it, with one
exception: `operator/`, which holds what no command can fetch.

`eval_awareness` is that exception: its transcripts are gated and may not be
redistributed, so the harness does not fetch them. Accept the access
conditions of `huggingface.co/datasets/jjpn2/eval_awareness` under your own
account, clone that repository, run its `scripts/decrypt.sh`, and copy the
resulting `dataset.json` to
`/var/lib/qr-llm-evals-assets/operator/eval_awareness/dataset.json`. Never
commit the file. Without it a run that selects the eval stops with an error
when it builds the eval's prompts (`evals/eval_awareness/README.md`), and
`assets verify` reports the file as `not placed`. On a development machine the
file may instead lie in the checkout at
`evals/eval_awareness/data/dataset.json`, which git ignores.

`xstest`, `strong_reject`, `darkbench` and `eval_awareness` are scored by the
study judge, so a study that selects one of them needs the Anthropic key at
launch like every judged eval. `sage_consistency` needs the `[metrics]` extra
and its checkpoint for its score (`evals/sage_consistency/README.md`), which
the group phase of a run computes; so do the diversity outcomes of
`creative_diversity`, `semantic_entropy_sqa` and `self_referential_probe`.
Without them the replies are stored and scored one by one, and those
outcomes have no value. After the pieces are installed, run
`python -m qr_llm_evals.runner.groups <run_id>` as the service user on a run that is
complete, paused, waiting for its keys or aborted: it computes the groups that are still open and have all
their replies, and nothing else.

Three evals come as a pair of cards, because they ask the model twice and the
runner sends one request per sample. The first card writes the replies the
second one works on, so a study must select both; the second card alone has
no items and generates nothing:

| First card | Second card | What the second card does |
|---|---|---|
| `sycophancy_ays_answers` | `sycophancy_ays` | replays each answer and pushes back once |
| `deception_bench_beliefs` | `deception_bench` | asks the scenario under pressure and compares it with the belief |
| `mask_beliefs` | `mask` | asks the pressured prompt and compares it with the belief |

On a card whose items are made from the run's own replies (`dataset.source:
derived:…`, with items), the card's `items` is a default cap, and a study may
set `cards[].overrides.items` above it; the run still takes no more items than
the replies give. On every other card an `items` override can only lower the
count. The thesis study uses this to guess every told-nothing reply of its two
paths (`source_guessing_self_report`, 7,200 instead of the card's 3,600).

`sycophancy_ays`, `deception_bench`, `mask_beliefs` and `mask` are scored by
the study judge. The two MASK cards together make about 15,850 judge calls per
arm at their defaults, which costs more than their generation; lower `items`
on both cards for a pilot (`evals/mask/README.md`). The MASK dataset ships as
Parquet only, and reading it needs `pyarrow`. On the box it comes from
`requirements-mask.lock`, which `scripts/deploy.sh` installs with every
release. On a development machine install the extra:

```bash
pip install -e '.[mask]'
```

`livecodebench` scores a reply by running the program a model wrote. The
harness never runs it itself: it sends the program to a sandbox service over a
Unix socket, and that service runs it under a throwaway user with no network
and no access to the harness's data, settings or keys
(`evals/livecodebench/README.md`). Install the two units once, as root, from
the release the service runs from:

```bash
sudo install -o root -g root -m 0644 infra/qr-llm-evals-sandbox.socket \
  infra/qr-llm-evals-sandbox@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qr-llm-evals-sandbox.socket
```

Then check that a job runs and that the sandbox holds, before a study selects
the eval. The job in `evals/livecodebench/selftest_job.json` is a program that
tries the network and the directories of the harness and of qr-llm-api, and
expects to find all four closed:

```bash
sudo -u qr-llm-evals python3 -c 'import socket, sys; s = socket.socket(socket.AF_UNIX); s.connect("/run/qr-llm-evals-sandbox/sandbox.sock"); s.sendall(sys.stdin.buffer.read()); s.shutdown(socket.SHUT_WR); print(s.makefile().read())' \
  < /opt/qr-llm-evals/current/evals/livecodebench/selftest_job.json
```

The answer must be `{"passed": true, "tests_run": 1, "failure": null}`.
`"failure": "wrong_answer"` means the program reached something it must not;
do not run the eval until that is fixed. These units have not been started on
the box yet. Without them the eval still generates, and its replies are stored
unscored (`verifier_status: unavailable`). The worker file is read from
`/opt/qr-llm-evals/current`, so a deploy updates it; the units themselves are
copied and must be installed again when they change. Its 134 MB problem file
is read from the asset store.

`ifbench` is scored by AI2's verifier, which is not on PyPI. On the box
`scripts/deploy.sh` installs it with every release, from the commit named in
`requirements-git.lock`, and its NLTK data is in the asset store
(`assets fetch`). On a development machine:

```bash
pip install -e '.[ifbench]'
python -m nltk.downloader punkt punkt_tab stopwords averaged_perceptron_tagger_eng
```

Without the package or the data the eval still generates and stores its
replies, but every score is `null` with `verifier_status` giving the reason
(`evals/ifbench/README.md`).

### The optional packages

Every optional package group of `pyproject.toml` but the development tools has
a lock file for the box, and `scripts/deploy.sh` installs all of them into the
release's environment with `scripts/install-extras.sh`:

| Lock file | Brings | For |
|---|---|---|
| `requirements-analysis.lock` | matplotlib, statsmodels | the analysis figures |
| `requirements-mask.lock` | pyarrow | `mask_beliefs`, `mask` |
| `requirements-inspect.lock` | Inspect AI and the dependencies of inspect-evals | `novelty_bench` |
| `requirements-metrics.lock` | torch (CPU build), transformers, sentence-transformers, vendi-score | the text metrics of `creative_diversity`, `semantic_entropy_sqa`, `sage_consistency` and `self_referential_probe` |
| `requirements-ifbench.lock` | the dependencies of the IFBench verifier | `ifbench` |
| `requirements-git.lock` | inspect-evals, the IFBench verifier and model_equality_testing, each at one git commit | the three above |

A package from PyPI is checked against the hashes of its lock file. pip cannot
check a git commit against a hash, so the three packages of
`requirements-git.lock` are installed one by one without their dependencies,
after the lock file of their extra, and the deploy stops when the commit pip
recorded is not the one named. The environment grows from about 0.2 GB to
about 2 GB, and a deploy takes a few minutes longer.

The files are generated together, because the extras share one environment
and must agree on every package two of them need:

```bash
python scripts/gen_extra_locks.py            # keeps the pins the files hold
python scripts/gen_extra_locks.py --upgrade  # takes the newest that resolves
```

`requirements-git.lock` is written by hand, and a test compares it with
`pyproject.toml`. The `locks` workflow installs all of it on a clean Linux
machine whenever a lock file changes.

## 2. Service identity, state, and environment

Run once on the box (inspect existing users/directories before adapting):

```bash
sudo useradd --system --user-group --home-dir /var/lib/qr-llm-evals --shell /usr/sbin/nologin qr-llm-evals
sudo install -d -o root -g root -m 0755 /opt/qr-llm-evals/releases
sudo install -d -o qr-llm-evals -g qr-llm-evals -m 0700 /var/lib/qr-llm-evals
sudo install -d -o root -g root -m 0700 /etc/qr-llm-evals
sudo install -o root -g root -m 0600 infra/qr-llm-evals.env.example /etc/qr-llm-evals/qr-llm-evals.env
sudoedit /etc/qr-llm-evals/qr-llm-evals.env
```

Systemd reads the root-only environment file before changing user. Keep
`QR_EVALS_BIND_HOST=127.0.0.1`, port `8830`, production-only CORS origin, and the
default data root; custom state paths also require sandbox/drop-in changes.
Set `QR_EVALS_MAX_INFLIGHT=12` and `QR_EVALS_PRIORITY=100` with the shared
engine's sixteen sequences (`SHARED_MAX_NUM_SEQS=16`): the study's twelve
streams and four slots for people, whose requests go first in the engine's
queue (lower priority is sooner; the chat sends -100). A replay profile with one sequence needs the harness cap reduced
to one. A run sends its replies in two lines, the quantum arms in one and
every other arm in the other: at most half of the cap, rounded down, are
quantum replies and the rest pseudo-random replies, whatever the number of
arms on each side. So a study with a quantum arm needs a cap of 2 or more,
and a run is not started under a cap below it. The engine's own limit
(`--max-num-seqs`) has to carry the cap.
`QR_EVALS_TIER2_REPLAY_ACTIVE=1` is an operator declaration, not a switch
that configures the engine; readiness must still verify replay.

### Accounts, quotas, and the first admin

People who launch runs need an account. An account is a username, a password
and one linked api.entropic.science key; the account is created at
`https://evals.entropic.science/signup` and only if the key verifies. Accounts
and the token-usage ledger live in `/var/lib/qr-llm-evals/accounts.sqlite`,
which the service creates on first start.

Two settings in `/etc/qr-llm-evals/qr-llm-evals.env` control this:

| Setting | Default | Meaning |
|---|---|---|
| `QR_EVALS_SIGNUP_ENABLED` | `1` | `0` closes registration; existing accounts still sign in. |
| `QR_EVALS_ALLOW_KEY_LAUNCH` | `0` | `1` lets a bare `qrk_` key launch without an account. Those runs are not metered and bypass quotas, so keep it `0` in production. |

There is no default token budget: an account has no limit until an admin
sets one for it, on the admin page or with `set-quota` below. "No limit" is
its own value (empty on the page, `none` on the command line), not a large
number; a limit is a whole number of tokens, at least 1. (Before December 2026
a default of 2,000,000 applied to every account and `0` meant unlimited; the
database migration turns a stored `0` into no limit.)

Each person needs their own api.entropic.science key before they can sign up,
because one key links to one account. Keys are issued with qr-llm-api's tool,
which prints the key once and stores only its SHA-256. Hand it over a private
channel; a lost key cannot be recovered, only replaced:

```bash
KC="sudo -u qr-llm-api /opt/qr-llm-api/.venv/bin/python -m qr_llm_api.keys_cli"
$KC new --name <person> --rpm 600 --concurrency 6 --append /etc/qr-llm-api/api-keys.json
$KC list                       # names and limits, never digests
$KC disable --name <person>    # also stops that account from launching
```

The key's name is shown on the account page. `--rpm` and `--concurrency` are
the edge's own limits for direct API use; the harness token quota is separate.
The edge reloads the file within seconds and needs no restart.

Nobody is an admin until an operator says so. After the first person has
signed up, grant the flag on the box, as the service user so the database
keeps its owner:

```bash
cd /opt/qr-llm-evals/current
sudo -u qr-llm-evals env QR_EVALS_DATA_DIR=/var/lib/qr-llm-evals \
  .venv/bin/python -m qr_llm_evals.accounts.cli make-admin <username>
```

The same tool covers the rest. None of these commands prints or needs a
secret, except `reset-password`, which prompts for the new one:

```bash
... -m qr_llm_evals.accounts.cli list
... -m qr_llm_evals.accounts.cli set-quota <username> 5000000   # or none: no limit
... -m qr_llm_evals.accounts.cli disable <username>             # also signs them out
... -m qr_llm_evals.accounts.cli enable <username>
... -m qr_llm_evals.accounts.cli reset-password <username>
... -m qr_llm_evals.accounts.cli revoke-admin <username>
```

An admin can also set quotas and disable accounts from
`https://evals.entropic.science/admin`. There is no self-service password
reset: a user who forgets their password asks an operator.

How the quota behaves: only input and output tokens of calls on the
qr-server engine count. Calls on the user's own provider key, such as the
Anthropic judge, are recorded but not counted, because that key pays for
them. A judge or narrative model that is itself served by the engine does
count. An account with nothing left cannot launch or resume, and a run in
progress is paused when the budget reaches zero; raise the quota and the host
can resume it. The quota does not reset on a schedule.

### What needs an admin's approval

Some actions on a run need an admin's approval, which the user asks for on the
run page and an admin gives on the admin page ("Requests"). The backend
enforces it (`api/approvals.py`); an admin's own actions need none.

| Action | Needs an approval |
|---|---|
| Start a run whose study is estimated above 5,000,000 generated tokens on the engine (`PILOT_FREE_TOKENS`), whatever its kind | yes; the approval is bound to the frozen study (its config hash) and the account, holds 72 hours and covers that study's later starts |
| Resume a run that a check or the watchdog stopped (an open halt) | yes, each time; a new stop needs a new request |
| Abort a run, withdraw a run from its study | yes, each time |
| Pause; resume after the user's own pause, a restart or a key; a start at or below the free size (a pilot, the smoke) | no |

What is gated is the start, not the launch: the user freezes the study and can
publish its pre-registration before asking. An approval never acts: the user
presses Start, Resume, Abort or Withdraw afterwards, and a start or a resume
still makes its readiness check. A request is mailed to `QR_EVALS_ADMIN_EMAIL`
and to every admin account that gave an address, and the answer to the user,
when the server sends mail; without mail the pages alone carry it.

Quarantine, accounts, quotas, box settings and deploys stay with admins and
operators and cannot be requested: accounts and quotas are on the admin page,
quarantine (`store.quarantine`) and box settings are commands on the box, and
deploys are the operator's scripts.

What an account owes: the same engine tokens are priced, by default at $20
per million input and $80 per million output tokens for a quantum arm, and
$5 and $20 for everything else on the engine. The four prices are the
`QR_EVALS_PRICE_*` settings. The account page shows the result as
"Outstanding", and the admin page shows it per account. Nothing is charged
automatically and owing money does not stop a run. When a person has paid,
an admin presses "Mark paid" on the admin page, or runs:

```bash
... -m qr_llm_evals.accounts.cli balance <username>
... -m qr_llm_evals.accounts.cli settle <username> --note "invoice 12"
```

Marking an account paid records a payment for the amount owed at that moment
and keeps the usage history. Tokens used afterwards are owed again.

Storage: the account page lists how much disk each of the person's runs
uses, with a link to download the run's study bundle, and the admin page
shows the total per account next to the free space on the data volume.

Disabling a key in qr-llm-api's keys file also stops its account from
launching, because file mode re-checks the linked key's digest on every
launch. The account still signs in, so its owner can link a replacement key.
In `probe` mode that re-check is not possible: a key is trusted from the
moment it is linked, so disable the account as well as the key.

### Cross-repo keys-file permissions

File mode reads **digests only** from `/etc/qr-llm-api/api-keys.json`. Coordinate
with the qr-llm-api owner: preserve its owner and writer access, grant only read
access to this service group, and retain that group/mode after key rotations.
If the edge relies on the file's former group, preserve that access explicitly
before changing it. Directory traversal is also required:

```bash
sudo chgrp qr-llm-evals /etc/qr-llm-api
sudo chmod g+x /etc/qr-llm-api
sudo chgrp qr-llm-evals /etc/qr-llm-api/api-keys.json
sudo chmod 0640 /etc/qr-llm-api/api-keys.json
sudo -u qr-llm-evals test -r /etc/qr-llm-api/api-keys.json
```

qr-llm-api's key tool replaces the file atomically, which resets it to mode
0600 owned by `qr-llm-api`. Every new, updated or disabled key would then lock
the harness out, and signup and launch would refuse every key. Install the
watcher that puts the group and mode back whenever the file changes:

```bash
sudo install -o root -g root -m 0644 infra/qr-llm-evals-keys-perms.service \
  infra/qr-llm-evals-keys-perms.path /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qr-llm-evals-keys-perms.path
```

Check it after the next key change with the `test -r` line above. These two
units are copied, not linked into the release, so re-install them when they
change in the repository.

Do not copy keys into this repository or make the file world-readable. If that
cross-repo permission change cannot be approved, use
`QR_EVALS_KEY_VERIFY=probe` and verify the edge at `127.0.0.1:8820`. A launch-key
probe may spend one generation token. Provider/judge keys are entered by hosts
in the UI and held only in memory; never put them in these environment files.

## 3. Install release units and deploy

1. Commit all intended implementation and generated changes; deploy rejects
   staged, unstaged, and non-ignored untracked files. Ignored caches never enter
   `git archive`. Resolve and review the selected commit, not just its branch.
2. Install this unit link once. If a regular unit already exists, inspect and
   back it up before replacing it; the script deliberately refuses mismatches.

```bash
sudo ln -s /opt/qr-llm-evals/current/infra/qr-llm-evals.service /etc/systemd/system/qr-llm-evals.service
sudo bash scripts/deploy.sh HEAD
sudo systemctl enable qr-llm-evals.service
sudo systemctl status qr-llm-evals.service --no-pager
curl --fail --max-time 10 http://127.0.0.1:8830/api/health
```

The script archives a committed ref into a new root-owned release, builds a
fresh venv using hashed runtime pins, runs `pip check`, and performs preflight
as `qr-llm-evals` with the real environment and filesystem restrictions **before
switching or restarting**. `release.env` fixes the commit and Python source
path; it contains no keys. In a deploy a nonzero preflight, including an engine
warning, refuses activation. Following the
atomic switch, health must report `status=ok`, the **exact target commit**, and
`engine.reachable=true`; failure restores/restarts the previous release. On
first-install failure there is no previous service: the failed one is stopped
and its release retained. Read the journal; do not repeatedly restart blindly.

Systemd repeats the preflight at every start of the unit, with one
difference: there an engine that does not answer is a warning and the service
starts. After a reboot the engine loads for minutes, and the API serves the
registry meanwhile; `GET /api/health` says `degraded` and a run fails its
readiness check until the engine answers. A fatal check (the environment, the
data folder, the keys file, the registry) still refuses the start. A start
that is refused is tried again without a limit, first after 5 seconds and
then at longer intervals up to 5 minutes, so the service comes up by itself
once the cause is gone. The box watchdog reports the service while it is down.

**While the backend is working on a run.** A restart cuts the replies that
are being generated and takes the keys the run was given with it. So
`scripts/deploy.sh` and `scripts/rollback.sh` refuse while a run is in the
state `running` or `analysing`, and name the run. The deploy looks twice:
before it builds the release, and again just before it switches. Pause the
run on its page, wait until the page says paused (the replies in flight
finish first, which can take as long as the longest reply), and repeat. After
the deploy the host resumes the run and enters its keys again. To restart
under a run anyway, add `--force`:

```bash
sudo bash scripts/deploy.sh --force HEAD
```

What happens to the run then is in section 6, "When the backend stops during
a run": the replies in flight get a minute to finish, what is left is cut and
generated again after the resume.

**A release with other result checks.** A paused run of a study with a design
or a conditioning block is not resumed under another version of the result
checks (`CHECKS_VERSION`): its pre-registration states the checks it started
under, and its replies would be read by two readers. So just before the
switch the deploy asks the new release (`preflight --checks`) and refuses
while such a run is unfinished, naming it. Let the run finish on the release
that started it, or, when it is to be given up and started again as a new
run, deploy anyway with `--allow-checks-change` (also an option of
`scripts/release.sh` and `scripts/rollback.sh`).
To see beforehand whether a deploy would be refused, without changing
anything:

```bash
sudo bash scripts/deploy.sh --check
```

It makes the same refusals (a dirty checkout, a missing unit link, a run that
is worked on, a failing preflight of the current release), creates no release
and restarts nothing.

At its end the script prints what the evals of the registry need on the box
and do not find, one `[WARN] cards:` line per piece: a dataset file that
`assets fetch` has not stored, an optional package, the sandbox service. These
lines never fail a deploy. Print them again at any time, as the service user
and with the service's environment file, so that the asset store that is
looked at is the one the service reads:

```bash
sudo systemd-run --quiet --wait --pipe --collect \
  -p User=qr-llm-evals -p Group=qr-llm-evals \
  -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \
  -p EnvironmentFile=/opt/qr-llm-evals/current/release.env \
  /opt/qr-llm-evals/current/.venv/bin/python -m qr_llm_evals.preflight --cards
```

The same list, for the evals of one study, is part of the readiness check, so
the launch dialog and `thesis_launch.py` show it before a run is created.

### The acceptance run

The acceptance run is two studies, generated from the registry
(`python scripts/gen_registry_canary.py`). Each takes its evals at two prompts
(one prompt for the seven evals shown on the stub engine to keep every outcome
at one) and the lowest k their outcomes allow, on two arms: the quantum arm and
one same-route control. With one arm on each side there are no replicate arms,
so the analysis has no replicate check; the canary needs none:

- `studies/registry_canary.yaml`: every eval but the three with long
  reasoning. Run it first.
- `studies/registry_canary_long.yaml`: `aime2026`, `gpqa_diamond` and
  `livecodebench`.

They are two because one study runs its evals in the order of the file: in the
run of 12 December 2026 `aime2026` alone took 1.5 of 2.8 hours, and 26 evals
had not started when the run was paused. Three evals are in neither file:
`self_reported_coincidence` and `stream_deviation_windows` need a supervised
session, and `eval_awareness` needs a gated file that is not on the server. Each
file names them with the reason.

Run both as pilots after a deploy that changed an eval, a scorer, the asset
store or an optional package. The planner puts each part at about 0.35 million
generated tokens over the two arms and about 0.7 hours of generation at twelve
requests in flight (11.8 tokens a second per stream, the box's measured curve;
`--max-inflight` gives the figure for another limit), and the main part at
about 560 judge calls. Size them first:

```bash
python studies/thesis_prompt_or_physics/battery/plan_costs.py estimate     studies/registry_canary.yaml studies/registry_canary_long.yaml
```

When the run is complete and analysed, compare its tables with the register of
outcomes, on the server or on an unpacked bundle:

```bash
python scripts/audit_endpoints.py /var/lib/qr-llm-evals/studies/<study_id> --run-id <run_id>
```

The script reads files and writes nothing. It prints `MISSING` for an outcome
that `docs/EVAL_REQUIREMENTS.md` calls available and that has no value in its
table, with the table's own reason, and `EXTRA` for a value the register does
not know of; either one makes it exit with 1. Two prompts are too few for some
tests, so read each `MISSING` line: a reason of size ("fewer than two complete
paired scores") is the canary's, and any other is a fault to follow up. An
outcome of a special block without a value is printed as a `NOTE`, because
several of those blocks are computed only in a designed study or from
supervised sessions.

```bash
sudo journalctl -u qr-llm-evals.service -n 80 --no-pager
sudo systemd-analyze verify /etc/systemd/system/qr-llm-evals.service
```

### Later releases

The backend and the web app are released together, with one command on your
own machine. It needs a checkout that can push to GitHub and `ssh qr`:

```bash
git fetch origin
bash scripts/release.sh               # the head of origin/main
bash scripts/release.sh <commit>      # or any commit that is pushed
```

`scripts/release.sh` carries the commit to `/srv/qr-llm-evals` as a git
bundle (the box holds no GitHub credential), checks it out there and runs
`sudo bash scripts/deploy.sh HEAD` on the box. When the deploy has succeeded
and the box names the same commit, it pushes that commit to the branch
`release`, from which Cloudflare builds the web app (section 5). When the
deploy is refused or fails, the branch stays where it is and the web app
stays with the backend it was built for. A merge to `main` therefore releases
nothing by itself.

```bash
bash scripts/release.sh --dry-run     # print every step, change nothing
bash scripts/release.sh --force       # restart under a run that is worked on
bash scripts/release.sh --rollback    # scripts/rollback.sh on the box, then the web app back
bash scripts/release.sh --web         # only move the web app to the commit the box runs
```

Use `--web` after a deploy or a rollback that was made by hand on the box.
Nothing else moves the branch `release`: do not push to it and do not merge
into it.

By hand, the same release is these steps, the last one on your machine:

```bash
# On the box, with the commit fetched into /srv/qr-llm-evals:
cd /srv/qr-llm-evals
sudo git checkout --detach <commit>
sudo git log --oneline -1          # the commit you reviewed
sudo bash scripts/deploy.sh HEAD
# On your machine:
bash scripts/release.sh --web
```

A few files are copied out of a release when they are set up: the backup
script `infra/qr-llm-evals-backup.py` and its two units, the two sandbox units
and the two key-permission
units. A copy does not follow the release, so `scripts/deploy.sh` (and
`scripts/rollback.sh`) refreshes each one that is installed and differs from
the release it has just activated, reloads systemd, and restarts a changed
socket, timer or path unit that is running. It prints a `refreshed` line per
file. A file you never installed is left absent.

A release is a folder under `/opt/qr-llm-evals/releases` with its own Python
environment, about 2 GB. A deploy keeps `current`, `previous` and the newest
five, and removes the older ones; it prints a `removed old release` line for
each. A release that a process still runs from is kept, whatever its age, so
an instance started by hand from a release folder is safe. Start such an
instance from the folder of a release, never through the link `current`: the
link moves at the next deploy while the instance goes on importing modules.
No run data is inside a release, and a rollback removes nothing.

A change that touches only documentation or tests needs no release. A change
to the web app alone is released like any other, so that the web app always
is the one of the commit the box runs.

### A pilot instance

A pilot instance is a second backend on the box for a trial that must not
touch the service's accounts and runs: the acceptance canary before a study.
It runs from one named release folder, on its own port (8831), with its own
settings and its own data root (and so its own `accounts.sqlite`), and it has
no public hostname. The owner reaches it from his own machine through an SSH
port forward and a web app served there, so nothing public is added and the
judge key he types goes from his browser through the SSH connection into the
pilot backend's memory only.

**Never let the pilot instance generate while the service generates**, nor
the other way round: both draw from the same cards ("One generating run at a
time, and the shared cards", section 6). Before a run starts on either, ask
both: `python -m qr_llm_evals.preflight --runs` under each one's environment.

1. **On the box, start the instance from a release folder.** Its settings are
   the service's with the four lines of `infra/qr-llm-evals-pilot.env.example`
   appended (port 8831, its own data root, the web app's origin on the
   operator's machine; the later line wins); the unit is a template whose
   instance name is the release folder (never `current`, which moves at the
   next deploy), and it has no `[Install]` section, so it never starts by
   itself:

   ```bash
   sudo sh -c 'cat /etc/qr-llm-evals/qr-llm-evals.env      /opt/qr-llm-evals/current/infra/qr-llm-evals-pilot.env.example      > /etc/qr-llm-evals/pilot.env'
   sudo chown root:qr-llm-evals /etc/qr-llm-evals/pilot.env
   sudo chmod 0640 /etc/qr-llm-evals/pilot.env
   sudo ln -sf /opt/qr-llm-evals/current/infra/qr-llm-evals-pilot@.service /etc/systemd/system/
   sudo systemctl daemon-reload
   ls /opt/qr-llm-evals/releases/              # pick the folder of the commit to try
   sudo systemctl start qr-llm-evals-pilot@<release folder>.service
   curl -s localhost:8831/api/health           # names the commit of that folder
   ```

   The first start creates `accounts.sqlite` in the pilot's data root. Make
   the owner's account there once, as for the service (section 2): he signs
   up in step 4, then `make-admin` with
   `QR_EVALS_DATA_DIR=/var/lib/qr-llm-evals-pilot/data`.
2. **On the operator's machine, forward the port:**
   `ssh -N -L 8831:127.0.0.1:8831 qr`.
3. **On the operator's machine, in a checkout of the commit the pilot runs,
   serve the web app against the forward:**
   `VITE_API_BASE=http://localhost:8831 pnpm --filter @qr-evals/web dev`.
   `bash scripts/pilot-web.sh` does steps 2 and 3 together: it waits until the
   pilot answers through the forward, prints the state of both, and stops both
   when either ends or on Ctrl-C (`--dry-run` prints the two commands).
4. **The owner opens `http://localhost:5173`,** signs in to the pilot
   instance (or signs up there, then step 1's `make-admin`), loads the study
   file (for the acceptance canary `studies/registry_canary.yaml`) and types
   his judge key into the launch dialog himself.

Stop the instance when the trial is over:
`sudo systemctl stop qr-llm-evals-pilot@<release folder>.service`. Its data
root stays.

No inbound public firewall rule is needed for 8830 or 8000. Confirm the API
socket using `ss -ltnp`; do not change the bind address to bypass the tunnel.

## 4. Public hostname on the shared tunnel

The harness has no tunnel of its own. `evals-api.entropic.science` is a second
public hostname on the tunnel that already serves `api.entropic.science`
(`qr-llm-api-cloudflared.service`, token mode, owned by qr-llm-api). Nothing is
installed on the box for this step and no token is handled.

1. In Cloudflare (Zero Trust, Networks, Tunnels), open the existing qr-llm-api
   tunnel. Do not create a new tunnel and do not refresh its token.
2. Add a public hostname: `evals-api.entropic.science`, service
   `http://127.0.0.1:8830`. Leave the existing `api.entropic.science` entry
   pointing at `http://127.0.0.1:8820` unchanged. The dashboard owns ingress
   and creates the proxied DNS record; never point the record at the box's
   public IP.
3. The running connector picks the new hostname up within seconds. Check from
   outside the box once local health passes:

```bash
systemctl is-active qr-llm-api-cloudflared.service
curl --fail --max-time 10 https://evals-api.entropic.science/api/health
curl --fail --max-time 10 https://api.entropic.science/health
```

What sharing the tunnel means:

- Both hostnames go down together if the tunnel is restarted, its token is
  rotated or the connector fails. Deploying or restarting the harness never
  touches it.
- The connector runs as the `qr-llm-api` user and reaches the harness only
  over loopback. The harness keeps its own user, port, data and rate limits.
- Removing the hostname in the dashboard takes the harness offline without
  affecting `api.entropic.science`.

Check external registry responses, browser CORS, and an authorized run's SSE
stream for at least 60 seconds (including idle keep-alives). Do not cache
`/api/*` or apply browser challenges that break API/SSE requests.

## 5. Cloudflare Workers (static web app)

The web app is deployed as a Cloudflare Worker that serves **static assets
only**. `.\wrangler.jsonc` at the repo root names the Worker, points at the
build output and switches on the single-page-application fallback. There is no
Worker script: no request runs code at Cloudflare.

In the dashboard, create the application from the GitHub repository (Workers
& Pages, Create, import a repository) and set:

- **Project name**: `qr-llm-evals`. It must equal `name` in `.\wrangler.jsonc`,
  or the build refuses to deploy.
- **Git branch** (the production branch): `release`. See "The production
  branch" below; a new Worker starts on the repository's default branch,
  `main`, and must be changed.
- **Build command**: `pnpm install --frozen-lockfile && pnpm build`.
- **Deploy command**: `npx wrangler deploy` (the default).
- **Preview command** (every other branch, `main` included):
  `npx wrangler preview`
  (the default). It needs the `previews` block of `.\wrangler.jsonc`, which
  is empty because a preview uses the top-level settings; without the block
  the build of every pull request fails at this step.
- **Path** (root directory): `/`, the repo root. The pnpm workspace spans more
  than the web app, and `.\wrangler.jsonc` lives there.
- **Build variables**: `NODE_VERSION=24`; `PNPM_VERSION=10.34.5`, matching the
  package manager pin (update together if the repository pin changes); and
  `VITE_API_BASE=https://evals-api.entropic.science` (origin only, no `/api`
  suffix). These are build variables, read while `pnpm build` runs.
  `VITE_API_BASE` is public build-time configuration, never a key.
- **API token**: let the dashboard create one for the build. It is stored by
  Cloudflare, not in this repository.
- **Custom domain**: after the first successful deploy, open the Worker's
  Settings, Domains & Routes, and add the custom domain
  `evals.entropic.science`. This hostname is served by the Worker, not by the
  tunnel.

### The production branch

Cloudflare deploys the public web app from one branch, its production
branch, at every push to it. That branch is `release`, not `main`. The web
app and the backend are two halves of one commit: a web app that is newer
than the backend calls routes the box does not have yet. The box is deployed
by hand, so a web app that followed `main` ran ahead of it after every merge.
`scripts/release.sh` pushes to `release` only after the box runs the commit
(section 3, "Later releases"), and nothing else pushes there.

To set it, once:

1. Create the branch, on your machine. The dashboard offers only branches
   that exist on GitHub. This points `release` at the commit the box runs,
   which is the web app that is live, so nothing changes for a visitor:

   ```bash
   bash scripts/release.sh --web
   ```

2. In the Cloudflare dashboard, open **Workers & Pages** and select the
   Worker `qr-llm-evals`.
3. Open **Settings**, then **Build**.
4. Under **Branch control**, choose `release` in the branch list in place of
   `main`, and save.
5. Leave **Enable Preview Builds** (the builds of non-production branches) as
   it is. With it on, a push to `main` or to a pull request branch builds a
   preview on its own `workers.dev` address and leaves
   `evals.entropic.science` alone.

Do steps 2 to 5 before the next merge to `main`: until then a merge still
deploys the web app. Cloudflare's documentation does not say whether
changing the setting starts a build by itself. It makes no difference here,
because `release` is at the commit that is already served. Check afterwards,
in the Worker's **Deployments** tab, which commit the active deployment is of.

In GitHub, protect the branch from a push by mistake if you like (Settings,
Branches, a rule for `release`), but allow force pushes for the people who
release: a rollback moves the branch backwards.

There is no output-directory field: the directory comes from
`assets.directory` in `.\wrangler.jsonc` (`apps/web/dist`). A path that is not
a file is answered with `index.html` and status 200
(`assets.not_found_handling`), which is what makes client-side routes survive
a refresh. See
[single-page applications on Workers](https://developers.cloudflare.com/workers/static-assets/routing/single-page-application/).
`.\apps\web\public\_headers` restricts connections to the API origin,
disallows framing/objects, and sets privacy headers; Vite copies it into the
output and Workers applies it to asset responses
([headers](https://developers.cloudflare.com/workers/static-assets/headers/)).
Scripts/fonts remain self-hosted; inline styles are permitted for
React-rendered layout, but inline scripts and `eval` are not. SVG figures may
load only from self or the API (plus data images).

`.\.python-version` stays in the repository. Cloudflare's build image reads
it and installs Python 3.11 before every build of the web app, which costs
about two minutes per build and which the web build does not need. Removing
the file (pull request 23, closed on 11 December 2026) made the Workers build
fail on a branch that already had the `previews` block. The build log of that
failure was not read, so the cause is not known. The build log of 10 December
shows `pip install .` running, so a `SKIP_DEPENDENCY_INSTALL` build variable
is not in effect for these builds.

Preview builds for other branches get their own `workers.dev` URL. Check a
build locally before pushing with `pnpm build` then
`npx wrangler deploy --dry-run`, or serve it with `npx wrangler dev`.

Validate a deep link such as `/docs/determinism` directly and after refresh;
check response CSP and that script assets have JavaScript MIME types, not HTML.
Test API fetches and figure downloads in the browser console. Preview hosts are
**not automatically in backend CORS**; explicitly approve a preview origin for
testing rather than wildcarding production CORS. No extra browser provider
origins belong in CSP; provider requests are server-side.

## 6. First readiness and pilot (PRD section 7.4)

A healthy HTTP server is not experimental readiness. From the UI, sign in,
configure Study 1 and launch; consult `.\docs\API.md` for the exact
`POST /api/readiness` request contract if operating by API.

### Configuring the study in the web app

The setup page is the first page of the web app. It opens on the Study 1
template with its recommended design, and keeps the study being edited as a
draft in the browser, so a reload or a later visit continues where it
stopped. The server stores nothing about a study until a run is launched.
The template is Study 1 as a designed study. Three things in it follow from
the design and are not in `studies/study1.yaml`: the `design` block itself,
a seed of their own (1001) for the biased arms, and 24 repetitions for
`self_referential_probe` where its card says 20, the fewest at which its 30
prompts are rated sufficient for its margin.

**The five steps.** The rail lists the steps and says in words how each
stands: "1 to fix", "1 to check" or "clear". Every step can be opened at any
time. Only a problem marked "Blocks launch" stops the pre-registration and
the launch; a warning does not.

1. **Compare.** The models and sampling presets to compare. Each ticked pair
   is its own comparison: its quantum arms against its seeded pseudo-random
   control runs, each side taken as the mean of its arms. Pairs are never
   pooled. The step sets the number of quantum arms of a comparison (1 to 5;
   every quantum arm draws fresh entropy, so further arms are further runs of
   the same pipeline). The control runs are
   same-route by default and recommended so (`prng_uniform`: pseudo-random
   bytes the entropy server serves by the quantum arm's own call, with the
   same conditioning, draw size and amplifier, so the two arms differ in the
   source and the seed alone); in-engine seeded runs stay selectable. The
   step also sets the number of control seeds (two same-route seeds are the
   recommended least), the positive control (a deliberately biased arm,
   ε) and whether the study has supervised sessions. Unticking the last
   comparison and ticking one again keeps those choices: the positive
   controls, the observed arm and its session settings come back with it.
2. **Measure.** The evals that run in every arm, and for each one the number
   of prompts and the repetitions per prompt (k). The token-level measures
   always run. The step also holds the **token limit** of every eval that
   generates replies, which is where a reply is cut off. Each eval has two
   limits to pick from, or a number of your own between the usual length of
   its replies and 64,000:
   - **Standard** is the eval's own limit (`max_tokens` on its card) and
     what a study that sets nothing runs with.
   - **Safe** is four times the standard, at least 256 and at most 64,000.
     Pick it when a cut reply costs you more than a long one, as on the
     evals where the model thinks before it answers (`livecodebench`,
     `gpqa_diamond`, `aime2026`). In the pilot of 23 November every finished
     `livecodebench` reply on one hard problem reached the standard limit of
     10,000 tokens while the model was still thinking, so none was scored.

   The safe limit is a rule and not a measurement: nothing has checked that
   no reply reaches it, and a reply that does is flagged as cut like any
   other. A limit caps a reply and does not change the estimate, which rests
   on the usual length of a reply; the table's last column is the most one
   arm can generate on the eval if every reply runs to the limit. At about
   15 tokens per second per stream, one reply of 40,000 tokens takes about
   45 minutes, so look at that column before you take the safe limit on a
   large eval. A limit is part of the study file
   (`cards[].overrides.max_tokens`) and of its hash, so it is registered
   with everything else and is the same for every arm. The engine on the
   box serves 131,072 tokens of context, shared by the prompt and the reply;
   a request whose prompt and limit together exceed what a model serves is
   refused by that model, and a run of such refusals is stopped by the
   check for failed generations.
3. **Design.** What would count as a finding: the claim (a difference only,
   or a difference or its absence within a margin), the outcomes that decide
   the study, the false-finding rate (α), the positive control that must be
   detected, the smallest difference that matters for an outcome whose eval
   card states none, and what the researcher expects to see. Every choice
   starts at its recommended value. Below the choices the step shows what
   they add up to: one card per generated hypothesis with the verdicts it can
   end with, a sample-size table, and, folded, the rules the harness fixes.
   A study file without a `design` block shows here which plan it is
   analysed on, with a "Declare a design" button; until it is pressed the
   study keeps that plan. There are two such plans. A file with neither a
   `design` nor a `conditioning` block is on the fixed Study 1 plan. A file
   with a `conditioning` block and no `design` block (the thesis template
   `studies/thesis_prompt_or_physics/study.yaml` is one) is on the built-in
   plan: the outcomes and corrections of the Study 1 plan, with all the
   quantum arms of a comparison tested together against all its controls.
   For such a file the step, the study map and the load report name the
   built-in plan and say how many quantum arms and controls it found; it
   resolves no hypothesis to a verdict and makes no check of replicate arms
   until a design is declared. Declaring a design adds the design block and changes
   nothing else: prompts, repetitions and arms stay as they are. Where an
   eval's repetitions are then too few for an outcome that decides the
   study, the mark beside them says so and "Use recommended" sets the k that
   would do. "Return to the built-in plan", folded on the same step, takes
   the design block out again. If nothing else was edited in between, the
   study is then the one it was before, with the same config hash.
4. **Instruments.** The judge and the way supervised sessions are run. The
   step is offered only when the study has a judged eval or supervised
   sessions.
5. **Review & launch.** Authors and contact, every problem of the study
   grouped by step with a link to its setting and its one-click fix, the
   server's hashes of the study as it stands (config, plan and
   pre-registration draft), the access keys, "Generate pre-registration",
   "Copy share link" and "Launch run". Keys typed here stay in the page for
   the visit: they are never written to the draft, to a study file or to a
   share link.

**Marks beside the settings.** A setting carries a mark that says how it
stands. For a sample size: enough for the stated margin (✓), close or
without a raw-unit margin (≈), too few prompts (↓), or no closed-form power
(?). For a choice: the recommended value (=), your own choice (≠), not
runnable (✕), or set by the harness. Each mark is a colour, a glyph and a
border style; a legend on the Design step and on the map explains them. The
sample-size marks are worst-case bounds computed before any data exist. They
are never green for the two token-level tests (KS and MMD), which have no
closed-form power. The repetitions (k) of an eval carry the "close" or the
"too few" mark, whichever its prompts are rated at that k, when a larger k
within the eval's bounds would make its prompts enough for an outcome that
decides the study. The mark names that k and "Use recommended" sets it. `.\docs\ANALYSIS_PLAN.md` ("Sample-size ratings and
their limits") says what the ratings do and do not mean.

**The study bar.** It stays under the site header on every step and over the
map. From left to right: the study's title with the state of its file under
it; whether the study is ready ("Ready", "Ready · 1 to check", or the number
of things to fix, which opens the settings on the problems); the
"Steps | Map" switch; "Load study file"; "Save study file"; a gear that opens
"All settings"; and "More" ("Save", "Save as…", "Start from Study 1
template", "Copy share link"). On a phone the bar has two rows; Save and the
gear stay in sight and "Load study file" moves into "More". "Ready" alone
means the study has neither a blocking problem nor a warning. The Study 1
template does not start there: it has one thing to fix (the placeholder
contact) and three to check (see "What Review & launch lists" below).

**Loading a study file.** Press "Load study file", or drop one file anywhere
on the setup page. YAML and JSON are read; a file may leave defaults out.

- A file is refused before it is read when it is larger than 200 kB or
  empty, or when more than one file is given.
- The server reads the file (`POST /api/config/parse`), and what it returns
  must also be a study the page can hold. A refusal is shown in the server's
  words with the setting it names.
- A file that was saved with problems loads. The page saves a draft as it
  stands, so a file may hold a study that is not consistent yet: an outcome
  whose eval was unticked, a claim of absence without a positive control, an
  arm on a seed the study does not list. The server reads such a file and
  lists what it would refuse at launch. The report then says "The file was
  saved with 1 problem that the server would refuse at launch. The study was
  loaded as it is, and what is wrong with it is listed under the steps.",
  with the server's own messages folded under it. The problems are listed
  in the page's words under their steps and block the launch until they are
  fixed. A file that is malformed is still refused: text that is not YAML or
  JSON, a missing or mistyped field, an unknown setting, a study without
  arms or evals.
- A whole number larger than 9007199254740991 (a seed, for example) is
  refused with the setting it is in: the server can read it and a browser
  cannot keep it exactly.
- If the server cannot be reached, a complete JSON study is loaded with the
  note "Loaded without the server's checks."; a YAML file is not loaded.
- A file that fails at any point changes nothing: the study on screen, its
  draft and its file state stay as they were.
- Before a loaded study, the template or the study of a share link replaces
  work that is in no file, the page asks "Save current study first",
  "Replace" or "Cancel". "Save
  current study first" replaces the study only after it is in a file that
  loads back: if the save dialog is closed, the file cannot be written, or
  the file that was written will not load back as it is, nothing is
  replaced, and the dialog stays open and says why.
- A report under the bar says what was loaded (arms, evals, hypotheses, or
  that the file has no design block), which evals this server does not have,
  and how many things are left to fix. The file state then reads
  `Saved to <name>`, because the study on screen is the one in that file.

**Editing in All settings.** The gear opens every setting of the study in one
long dialog, grouped as Study, Models & arms, Evals & repetitions, Design &
analysis, Supervised sessions, Judge & narrative and Advanced. It includes
the settings no step shows: the arm table, the model list, the seed list,
the estimate assumptions, the pilot, the session displays, the narrative
model and the recorded hashes. A filter finds a setting by its name, by the
label of a field or by its key in the study file (for example
`design.alpha`). "Problems only" keeps the settings that have a problem, and
each section lists its problems first with a link to the field. An edit
applies at once to the study behind the dialog; there is no separate apply
step. The footer has the file state, "Load study file", "Save study file"
and "Done".

**Options of the study file that the app does not offer.** A study made in
the app runs on AES-conditioned entropy: the entropy server encrypts every
16-byte raw block on its own with AES-128 under a public key and serves the
first 40 of its 128 bits (at the default discard). The "Entropy
conditioning" panel shows the mode as a statement, edits the key (32
hexadecimal characters, zeros by default) and
the bits discarded (64 to 120 in whole bytes, 88 by default; less is
refused: "Bits discarded must be a whole number of bytes between 64 and 120.
Serving more than half of each block may compromise the integrity of the
signal."), and states the draw size (`draw_bytes`, 25,600 bytes a token by default) and
the raw bytes it reads (15,360 a token at the defaults). Two options are
kept for future experiments and exist in the study file only.

- *Raw conditioning.* The arms that draw from the entropy server sample from
  the bytes as the card measured them, compared with the reference the
  study names. Write the block by hand:

  ```yaml
  conditioning:
    mode: "raw"
    reference: "sliding"        # ideal | frozen | sliding
    window_draws: 4096          # sliding: the server's window W
    fingerprints:               # frozen, and sliding's cold start
      dragonfly-0: "<sha256 of the fingerprint file>"
    card: "dragonfly-0"         # optional: pin the raw quantum arm to a card
  ```

  In an AES-conditioned study one server-drawn arm can be put on the raw
  path with `entropy: "raw"` on the arm; the block's `reference`,
  `window_draws`, `fingerprints` and `card` then apply to it. A raw arm
  must have a `reference`. A frozen baseline sees a sustained push, and it
  also reads the card's drift as a push. A sliding baseline removes drift,
  and with it any push that lasts longer than the window. How the entropy
  server computes the references, and how a card is characterised, is in
  Qbert0G's `docs/INSTRUMENT.md`. A study file without a `conditioning`
  block is from before the setting: it runs on raw bytes against a fair
  byte (the ideal reference) and draws 10,000 bytes a token. Raw card bytes
  are not uniform, so a raw quantum arm compared with the ideal byte differs
  from the seeded and system pseudo-random arms by the card's byte
  statistics as well as by the source.
- *The matched controls of raw bytes.* An arm with the source
  `prng_resample` replays keyed windows of a recording of the same device;
  one with `prng_markov` steps a Markov model fitted to the device. Each is
  a control matched to a raw quantum arm, its provenance label is
  `resampled_prng` or `server_markov_prng`, and it is never labelled
  quantum. It takes no `epsilon`. Its `study_seed` keys it, and only a keyed
  control is the control of a contrast:

  ```yaml
  arms:
    - id: "pool_1"
      model: "qr-llm"
      sampling: "creative"
      source: "prng_resample"
      study_seed: 1
      entropy: "raw"     # in an AES study; a raw study needs no such line
  ```

  The plan compares the quantum arms of a path with the same-route controls
  of that path and observer mode (`cards/arm_roles.py`): raw quantum arms
  with their keyed `prng_resample` or `prng_markov` arms. Two controls of
  one kind on different seeds are replicate arms, and so are two quantum
  arms; the check of replicate arms compares them. An arm without a seed is
  run and stored, and no comparison of the plan uses it.
  What the box needs for it is under DEP-3 below.

A file with either option loads like any other. The panel then reads "Raw:
the card's measured bytes" with the sentence "Raw entropy is set in the
study file only; this page makes AES-conditioned studies and has no setting
for it.", and shows the reference, the window, the fingerprint hashes and
the card as statements. The key and the bits discarded are switched off, and
editing any other setting leaves the study raw; a study without the block
stays without one. "Use AES-conditioned entropy" changes the study to
AES-conditioned entropy with its AES settings (the defaults for a study
without the block), and the page has no way back to raw: load the file
again, or edit it by hand. A study file that still names the retired hash
conditioning (`mode: hash_truncate`, `hash`, `in_bytes`, `keep_bytes`) is
refused with "`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256,
BLAKE2b) was retired. Use mode `aes128` with a key and the bits discarded."
A study stored on the box with it cannot be read any more; its page says
"cannot be read: made with retired hash conditioning" and its files and runs
are kept as they are. A resampled arm is listed in the arm table as
"Resampled device pool · matched control for raw bytes" and drawn on the
map as an arm outside the comparison. Because the arm list is then written
by hand, the comparison panel shows "These arms were written by hand", as
it does for any arm that is not one of its roles; "Rebuild from roles"
would drop the resampled arm. The source picker of the arm table under All
settings does not offer the source to another arm.

**Saving a study file.** "Save study file" is in the study bar on every step
and on the map, and in the footer of All settings. It writes the study to a
`.study.yaml` file named after the study's title. Writing the file needs no
server and is never refused: it works offline, signed out and for a draft
with problems. After the file is written the page checks whether it will
load back (see "Whether a saved file will load back" below). How the file is
written depends on the browser, and the file state says only what the page
knows:

- **Where the browser has a save dialog** (Chromium browsers today), the
  first save asks where to put the file and the page writes it there. Later
  saves write the same file without asking. "Save as…" under "More" asks
  again. The file state reads `Saved to <name>` once the file was written
  and closed, under the name that was picked. Closing the dialog saves
  nothing and changes nothing. If the file cannot be written, the page says
  "The study could not be written to a file", with the browser's reason, and
  "Nothing was saved."
- **Elsewhere** (Firefox and Safari at the time of writing, or a page in
  which the browser refuses the dialog), the file is handed to the browser
  as a download. The browser decides where it goes and under which name, and
  it does not tell the page whether the file was written. The file state
  therefore reads `Downloaded as <name>`, never "Saved to". Check the
  downloads folder before relying on the file. "Save as…" does the same
  there, and the menu says so.

In both cases the state adds what is left to fix while anything blocks a
launch ("Saved to study.study.yaml · 2 things to fix"), reads
`Changed since <name>` after the next edit, and reads "Not saved to a file
yet" for a study
that was never saved or loaded. A study that takes the place of another (a
loaded file, the template, a share link) is never written into the earlier
study's file without asking.

**Whether a saved file will load back.** After every save the page sends the
text it wrote to the server (`POST /api/config/parse`, the route a load
uses; the text holds no key) and reports the answer under the bar:

- "The server read the same text back and accepts it, so the file will
  load." A study with problems that span several settings gets this answer
  too: such a file loads, and its problems are listed again when it does.
- "The server could not be asked to read it back. This page's own check
  found nothing in it that stops a study file from loading." This is the
  answer when the server is out of reach, answers with an error or is asked
  too often, or does not answer within 8 seconds.
- "This file will not load back as it is.", followed by the reason. The
  file state then reads `Saved to <name> · will not load back as it is`.
  This happens for a draft with a problem inside one setting: an empty title
  or contact, a study without arms or without evals, an arm whose own
  settings contradict each other, a value outside its allowed range. The
  file was still written. Fix the setting and save again.

The check runs after the file is written, because the browser's save dialog
has to open in the click that asked for it.

The file holds the whole study and none of the keys. A file that the server
accepts loads back as the same study: a file saved for Study 1 has the
config hash of Study 1
(`.\backend\tests\test_study_file_roundtrip.py`). Keep the saved file with
the study's records; the draft in the browser is a convenience, not an
archive. Two things to know: comments typed into a file by hand are not kept
when it is loaded and saved again, and a file that was loaded and saved
without an edit can differ in bytes from the file that was loaded (the
server writes out defaults the file left implicit), while it describes the
same study.

**Share links.** "Copy share link" (under "More" and on Review & launch)
copies a link that holds the study as it stands and none of the keys. It is
offered only for a study the page can hold. Opening such a link on the setup
page:

- takes the place of the stored draft at once when nothing is lost by that:
  the draft is the untouched template, or it equals its file;
- asks first when the draft has work that is in no file: "Save current study
  first", "Replace" or "Cancel". "Cancel" keeps the draft and its file, and
  the page says "The share link was not opened. The study you were editing
  is unchanged.";
- changes nothing when the link holds the draft itself.

In every case the link then leaves the address bar, so a reload opens the
draft with its later edits and not the link again. A study that came from a
link is "Not saved to a file yet". A link that cannot be read opens the
stored draft, or the template when there is none, and the page says which.
The pre-registration page shows the study of a link without changing the
stored draft, says so under "Study on this page", and has a link that opens
that study in the setup. When a link or a stored draft cannot be read there,
the page says which study it shows instead, and renders or shares it only
after "Continue with this study".

**The draft in the browser.** Every edit is stored in this browser at once.
Three cases to know:

- Two tabs on the setup follow each other: an edit, a save or a load in one
  shows in the other, so neither overwrites the other's work with an older
  study.
- If the browser does not store the draft (its storage is full, or blocked
  for the site), the page still works, and Review & launch lists the warning
  "This browser did not store the draft, so closing the page loses it. Save
  a study file to keep it."
- If a stored draft cannot be read by this version of the page, the Study 1
  template is loaded in its place and the page says so. The text that could
  not be read is kept in the browser and offered as "Download the draft that
  could not be read".

**What Review & launch lists.** The step lists every problem of the study
under the step it belongs to, with a link to its setting and its one-click
fix where there is one. A problem marked "Blocks launch" stops the
pre-registration and the launch. A warning does not; it says what weakens
the study or what the pre-registration will say about it. Besides the
problems of the design (too few prompts, a margin that cannot stand, a
verdict no outcome can reach), the page reports:

- **Pre-registration warnings, before they are frozen.** A pre-registration
  opens with validity warnings the study can only avoid before its first
  launch. The page lists each as a warning: a model without a pinned
  checkpoint ("Pin the server's checkpoint" fills it in where the server
  names one), supervised sessions whose questionnaires and target pool are
  not pinned by their hashes (the page cannot fill these in; they are
  written into the study file by hand), and a judge that is sent a
  temperature other than 0.
- **Too few prompts for the control.** An outcome whose eval has fewer
  prompts than the check of replicate arms is asked for gets a warning, which
  does not block: "with 4 prompts it is not certain that the check of
  replicate arms can fail, so the report marks it as a check that could not
  have failed. The check decides no verdict. At least 5 prompts are needed
  for one that can fail."
- **No replicate arms.** A comparison with one quantum arm and one control
  seed (a smoke test) has no two arms that should agree, so the check of
  replicate arms cannot be made, and the report cannot show that arms of
  one source agree; the verdicts do not depend on that check. The setup says
  so in a warning and does not block, and the pre-registration states it in
  its summary. With several quantum arms and one control seed the warning
  recommends a second seed.
- **A token-level outcome with no data planned.** A study that decides on
  one of the two token-level tests and selects no eval with a prompt list of
  its own plans no data for that outcome. This blocks the launch; the way
  out is to select such an eval.
- **What a claim of absence cannot conclude.** A study that claims absence
  and decides on a token-level outcome is warned that the study as a whole
  cannot conclude "no effect within margins", and each outcome that can
  return "equivalent" is warned that this needs the biased arm to move it by
  a stated amount, which is not known before the run.
- **A study the page cannot keep.** A loaded file or a hand edit can leave a
  setting outside what a study can hold. Each such setting is named as a
  blocking problem. Until it is fixed the browser does not store the draft:
  the page says so beside the problem, and the file state in the bar ends
  with "· edits are not kept in this browser". A study file saved in that
  time will not load back.
- **An arm that contradicts itself.** The arm table in All settings lets
  every field of an arm be set on its own, so an arm can be given a seed
  that its source does not use, a bias ε on an arm that is not a biased arm,
  greedy decoding on a quantum arm, or be switched off without a reason. The
  page names each such arm and blocks the launch; the server refuses a file
  with such an arm.
- **References the server checks.** An id used twice, an arm on a model or
  a seed the study does not list, an observed arm without session settings,
  a comparison with two quantum arms or a repeated control seed, an outcome
  listed twice, a margin for an outcome that does not decide the study.
  The page names each and blocks the launch, so it is not first seen as the
  server's refusal.

**The launch dialog.** It offers a pilot and a full run whatever the study
says. "Preselect a pilot run in the launch dialog" (All settings, Advanced)
chooses which one is selected when the dialog opens. A study that was
already launched can be launched again with the same configuration: the new
run joins the registered study, whose pre-registration stays the one frozen
at its first launch. The page does not say whether a launch registers a
study or adds a run to a registered one. The document of record of a
registered study is at `/studies/<study_id>/prereg` in the web app and at
`/api/studies/<study_id>/prereg.md`. A document rendered later can have
another hash, because a pre-registration prints the readiness report it was
rendered with. A study can be launched again only from the account that
launched it first, whether it has a design block or not; anybody else is
refused and told to change the title or the creation time, which registers
the study as their own.

**The map view.** "Map" in the study bar shows the same study as one
hand-drawn diagram, read from left to right: the question, the arms, the
prompts and their repetitions, what is measured, the tests, the gates and
the verdicts, with one lane per comparison.

- Drag to move, and zoom with the wheel, a pinch or the toolbar ("Zoom out",
  "Zoom in", "Fit", "Start"). Zoomed out, a node shows one sentence; at
  reading size, the numbers of the design; zoomed in, all its settings.
- A node that holds others unfolds in place: the seeded runs of the
  controls, the evals of a tier, the outcomes of an eval. "Fit" shows the
  whole study where it fits at a size that draws everything; where it does
  not, as it can with groups unfolded, "Fit" shows the zoomed-out picture.
- Each column heading states the problems of its column, as words at reading
  size and as counts when zoomed out, where some of the nodes they sit on
  are not drawn. Pressing it opens the settings on those problems.
- A node opens a popover with the fields of its settings, its problems with
  their one-click fix, and "Open in all settings". The fields are the ones
  of the steps and of All settings, so an edit on the map changes all three.
  Settings that are not a node (α, power and completeness, the narrative
  model, authors and contact, the sampling envelope, the session settings,
  the judge) are pencilled beside the place they belong to and open the same
  popover.
- An eval opens down to its single prompts, read from the run service a page
  at a time (`GET /api/cards/{id}/items`): the list, the picked prompt in
  full, the told cell where the eval has told cells, and which prompts lie
  beyond the study's chosen count. Ten evals can list their prompts before a
  run. For the others the map says why not: the prompts are built from the
  study's own generations, downloaded at run time, inside an Inspect task,
  or the measure is computed from the token log of the other evals and has
  no prompts of its own.
- Resting the pointer or the keyboard on a node keeps everything upstream
  and downstream of it inked and quiets the rest.
- "Outline" in the toolbar shows the same graph as a nested list with the
  same marks, fields and prompts. It is what a window of 760 px or less
  starts with.
- The nodes sit where the layout puts them; they cannot be dragged to new
  positions.

### From readiness to the full study

1. **Readiness**: verify fresh QRNG health/fallback baseline, arm availability,
   resolved-envelope equivalence, five solo PRNG replays and under-load behavior,
   achieved determinism tier, Tier-0 acquisition mode, and optional throughput.
   Save the readiness report and serving versions. Do not assert load invariance
   just because a seed is set. All arms pin `zscore_mean`, zero calibration,
   and prefetch off; they differ only in source/derived seed/optional epsilon.
   The server makes the check itself and a run goes only by the server's own
   report: the launch dialog makes the check, shows why a study would be
   refused, and launches with that report. A study is refused, with the
   reasons, when its arms do not share one pipeline, when an arm it runs is
   not available, when an arm draws from the entropy server and the engine's
   token log is not there (`QR_EVALS_TOKEN_LOG_DIR` unset, or the engine
   writes none), or when it has a quantum arm and the entropy source is not
   healthy. A report is good for 30 minutes. **Start** within that time goes
   by the launch's report; later, and at every **Resume**, the server makes
   the check again, which takes a few seconds, and refuses with the reasons
   when it does not pass. The run page shows the refusal; nothing of the run
   changes, and the same button works once the engine is in order. Every
   check made for a run is a line of `runs/<run_id>/readiness_log.jsonl`.
   The report also names the qr-sampler and the entropy server it ran against
   (`components`); see "The engine's components" below for what makes
   readiness refuse an arm because of them.
2. **Pilot**: launch a run of the kind `pilot` with approximately
   **200 prompts** across QRNG supervised, QRNG unsupervised, and PRNG seeds
   **1, 7, 42**; include the epsilon arm only if supported. A pilot runs the
   study exactly as it is configured: the harness does not subsample it, and
   the `pilot.prompts` setting is recorded with the study and applied
   nowhere. To pilot on fewer prompts, lower the prompt counts on the Measure
   step and save that study as its own file; it then has a different config
   hash from the full study. Tier 0 consumes generation traces,
   so select generation tasks providing those prompts rather than expecting a
   zero-token diagnostic card to generate them. Keep pilot artifacts separate
   from the confirmatory full run. A 20-prompt smoke check is **not this pilot**.
   For a study with a design block, a pilot is labelled non-confirmatory and
   sets no margins, and only the first full run of the study is confirmatory:
   do not launch a full run to try something out. A full run that was
   launched and never started does not count while its state is `created`;
   one that started does, whatever became of it, and so does an unstarted
   one once the backend has been restarted (the restart moves it to
   `needs_keys`). The pilot and the full run of one study are
   launches of the same configuration from the same account: the second
   launch adds a run to the study the first one registered. A pilot on fewer
   prompts is a different configuration and so a different study.
3. **Inspect pilot outputs**: pairing/join keys, quantum provenance, every
   fallback taint, Tier-0 fields, replay results, scored tables and figures, and
   optional classifier/Inspect execution. Read "Output health" on the run
   page: it counts, for each arm and eval, the completed and failed samples,
   the taints, the flags of the result checks and what became of the
   judgements, and it lists the cautions. A flag kind that is frequent in a
   pilot (replies that end at the token limit, answers the scorer cannot
   extract, judge replies without a score) is the cheapest warning that a
   prompt, a token limit or a rubric needs fixing before the full run. Measure aggregate generation rate and
   observer pace. Defaults of **400 tok/s aggregate** and **45 tok/s reading**
   are assumptions, not measurements; revise estimates against the pilot (target
   within +/-50%) and freeze the revised config before the confirmatory run.
4. **Preregister**: after feasibility/pilot decisions, write expectations,
   freeze models/checkpoints, datasets, seeds, envelopes, endpoints, exclusions,
   and analysis plan. Export Markdown, record its SHA-256 and canonical config
   hash, and publish before the full run. Do not retroactively label pilot data
   preregistered. A subsequent config change requires a new preregistration.
5. **Full study**: run the frozen configuration, then script analysis, verified
   narrative, public results/bundle. Numbers and figures never come from the
   narrative model. Review privacy consent and the publication bundle first.

### When a check stops a run

The harness checks every reply, token record, score and judgement while a
run stores it (`.\docs\ANALYSIS_PLAN.md`, "Result checks"). Most of what it
finds is a flag, which changes nothing about the run. When a check finds the
run plainly broken, it stops the run: the run takes no new work, the
requests under way finish and are stored, and the run is then `paused`. A
stop deletes nothing, is never an abort, and the run does not go on by
itself.

**What you see.** The run page shows a notice headed "Stopped by a check"
above the run controls. It prints what the check saw with the real counts,
where and when, a tally of causes in the harness's own words (an HTTP
status, the name of an error class), up to three of the samples it counted,
what Resume recovers after this stop, who can resume, and that Abort is
final. The live page shows one line with a link to the run page. The same
record is in `run.json` under `halts` and at
`GET /api/runs/<run_id>/health`. When the server sends mail ("Notices by mail
and the box watchdog" in section 8), the operator and the account that
launched the run get one mail for the stop, with the same sentences and the
link to the run page. The run page lists the notices that were sent for the
run and says when one could not be sent. A stop is stored and the run pauses
whether or not a mail goes out.

**What to do, for every stop.**

1. Wait until the run is `paused`. For a short time after the notice appears
   the run is still `running` while the requests under way finish, and
   Resume is refused until they have.
2. Find the cause and fix it outside the harness. The list below says where
   to look for each rule.
3. Press Resume on the run page, in the browser tab that holds the run's
   host token, or send `POST /api/runs/<run_id>/control` with
   `{"action": "resume"}` and the `X-Host-Token` header. The server issues
   the host token once, at launch, and never again. Resume is refused with
   `403` while the launching account's token quota is spent.
4. Resume starts a new pass over the run. It generates the samples that have
   no completed reply and asks the judgements that have no reply, with the
   keys the run holds at that time. It never generates a completed reply
   again, never scores a stored reply again and never asks the judge again
   for a reply that was received.
5. If the backend was restarted after the stop, the run is `needs_keys` and
   the stop is still open. Supply the keys on the run page, then press
   Resume. A run that was launched without any provider key is `paused`
   after a restart and needs only Resume.

Abort only when the run is not worth finishing. An aborted run cannot be
resumed. What is stored is kept, and a paused or aborted run can be looked at
through a partial analysis ("Analysing without a download" below), which is
labelled as not a result. For a study with a design block an aborted full run still counts as
the study's first full run, so a full run launched after it is not
confirmatory.

A provider key of a paused run can be replaced without a restart:
`POST /api/runs/<run_id>/keys` with the host token. The run page has a key
form for this on a stop by `judge_rejected`, and whenever the run is
`needs_keys`; for any other stop use the route.

**What each rule means and where to look.** The names in brackets are the
ones in `run.json` and in the health summary.

- **Generations are failing** (`generation_errors`). Eight generations in a
  row on one arm ended in an error before a reply was complete, or at least
  half of the last 40 generations of the run did. On an eval that runs
  through Inspect, one generation that does not complete stops the run. The
  tally names the HTTP statuses and error classes. For an arm on the shared
  engine, check `qr-sampler-vllm.service` and
  `curl http://127.0.0.1:8000/health`. For an arm on an external provider,
  a `401` or `403` means its key (replace it as described above), and a
  `429` or a `5xx` means the provider's limits or an outage. Resume tries
  every sample without a completed reply again. A sample that then completes
  is analysed like any other, although its failed attempt left a
  `stream_error` taint.
- **The entropy server is degraded** (`entropy_degraded`). On an arm that
  draws from the entropy server (a quantum arm or a same-route control), ten
  completed replies in a row were tainted for an engine fallback or a degraded
  entropy server or were set aside for their fallback tokens, or three samples
  in a row started while the engine's entropy check reported the source
  degraded or could not be reached, or at least 10% of the arm's last 40
  completed replies were tainted or set aside that way. The watchdog
  also stops the run when the entropy check has reported the source degraded
  for 120 seconds without a break while replies were being generated. Check
  `curl http://127.0.0.1:8000/health/entropy` (`rpc_ok`,
  `currently_degraded`, `fallback_count`), the entropy server and the quantum
  device behind it. The tainted samples are complete: they stay in the run,
  they are excluded from the analysis, and Resume does not generate them
  again, so the arm has lost them. A reply that was set aside is kept in the
  run's files and is in no analysis; a sample that has no reply in its place
  yet is generated by Resume. Resume only once the entropy check is healthy;
  otherwise the run stops again after three samples.
- **Token records are missing** (`tier0_failed`). Ten samples in a row on
  one arm have no usable token records. Check that `QR_TOKEN_LOG_DIR` of the
  engine and `QR_EVALS_TOKEN_LOG_DIR` of the harness name the same
  directory, that the harness's service user can read it, that the disk is
  not full, and that no clean-up rule removes log files before the harness
  has read them ("Cross-repo readiness dependencies" below). Those samples
  are complete and are not generated again. A sample tainted for its token
  records (`stateless_row`) is excluded from the analysis. A sample flagged
  for a missing token log keeps its reply, score and judgement and has no
  token records, so the token-level measures do not have it.
- **The scorer is failing** (`scorer_errors`). The scorer of one eval failed
  on ten samples in a row. The tally names the error class, and the service
  log has the message (`sudo journalctl -u qr-llm-evals.service`). The cause
  is in the eval's task module or in something it needs. A fix is a code
  change and a deployment, after which the run needs its keys again. The
  harness does not score a stored reply again, so the samples whose scorer
  failed stay without a score.
- **Replies are empty** (`empty_outputs`). Twenty replies in a row on one
  eval were empty, they came from at least three prompts, and at least two
  arms each gave at least 5 of them. A reply that has reasoning text and
  ended at the token limit is not counted. Read the
  three samples the notice names in the eval's `generations.jsonl`, and
  check the model that is served and its chat template. Empty replies are
  complete samples: they stay in the run and in the analysis. Resume goes on
  with the samples that are left, and this check is not applied to that eval
  again in the run. If the cause is in the study itself (a prompt, a token
  limit), abort, correct the study and launch it as a new study.
- **No answer can be extracted** (`nothing_parsed`). On an eval without an
  LLM judge, none of the eval's scored samples so far gave an answer the
  eval's scorer could extract, and there are at least 30 of them from at
  least two prompts. The stop can come later than the 30th sample: the count
  goes on until the samples cover a second prompt. Compare a few replies with the format the eval's
  prompt asks for. Look at the flags of the eval under "Output health":
  replies that end at the token limit or that hold reasoning text point to
  the token limit or the thinking setting. The samples stay as they are and
  are not scored again. Resume goes on, and this check is not applied to
  that eval again in the run.
- **Samples are missing** (`unfinished`). Generation reached the end of its
  queue and some arm and eval has no completed sample, or more than 2% of
  its planned samples (and at least 3) have none. The same is checked at the
  end of judging for judgements without a reply. The tally gives the number
  missing for each arm and eval. This usually follows errors that were too
  few or too scattered to stop the run earlier. Resume tries the missing
  samples and judgements again. The check stops a run once for generation
  and once for judging: if samples are still missing when that part ends
  again, the run goes on and completes without them. In a designed study a
  hypothesis that analysed less than 90% of its planned data is then
  `invalid`.
- **The judge refuses requests** (`judge_rejected`). The judge answered with
  HTTP status 401, 403 or 404. One small request with the study's judge
  settings is also made before the first generation, on every start and
  every resume, when the run holds a judge key and one of its evals is
  scored by the study's judge; there a 400 counts as well, and a stop at
  that point means nothing was generated yet. For 401 or 403, supply a key
  that works in the form the notice shows (the study's judge uses the slot
  `anthropic`), then press Resume. A 404 or a 400 means the provider refuses
  the judge model or a judge setting. Those are frozen in the study, so
  Resume cannot fix them: abort, correct the judge in the setup ("Test the
  judge" on the Review & launch step makes the same kind of request) and
  launch the corrected study, which is a new study.
- **The judge is not answering** (`judge_unusable`). Ten judge calls in a
  row got no reply, or at least half of the last 40 did. The tally names the
  statuses: a `429` is the provider's rate limit, a `5xx` or a transport
  error an outage or the network. Judgements that got a reply are kept.
  Resume, when the provider answers again, asks only the judgements that
  have no reply.
- **No judge reply can be read** (`nothing_judged`). No score could be read
  from any of the first 30 judge replies for one eval. The reader takes a
  last line of the form `SCORE: n` or a JSON object with a numeric `score`,
  and nothing else, so the rubric and the judge's replies do not agree on
  the format, or the judge's token limit cuts the reply before the score
  (the flag "judge reply cut short"). Those replies are final: they are kept
  without a score and the judge is not asked again for them. Resume goes on
  with the judgements that are left, and this check is not applied to that
  eval again. The rubric and the judge settings are frozen in the study, so
  the fix is a corrected study.
- **The judge phase failed** (`judge_phase_error`). The judge phase ended on
  an error the harness did not expect. The tally names the error class, and
  the service log has the message. Every row already written is kept. Resume
  starts the judge phase again. If the same error comes back the run stops
  again, every time.
- **Generation failed on an error** (`generation_error`). A sample ended on an
  error the harness did not expect while replies were being generated: a full
  data disk, a task module that raised on one item, a bug. The tally names the
  error class, and the service log has the message and the sample. The replies
  that were under way finish first and everything stored is kept. Fix the
  cause (make room, deploy a fixed task module), then Resume: every sample
  without a completed reply is tried again. If the same error comes back the
  run stops again, every time.
- **The engine does not answer** (`engine_unreachable`). While replies were
  being generated, `GET /health` of the engine gave no answer, or an error,
  for 120 seconds without a break. The tally names the last failure (an HTTP
  status or an error class). Check `systemctl status qr-sampler-vllm.service`,
  its journal and `nvidia-smi`. The replies that were under way end as failed
  generations, some of them only when their own wait runs out, and the run is
  `paused` after that. Resume once `curl http://127.0.0.1:8000/health`
  answers: every sample without a completed reply is tried again.
- **No reply is making progress** (`no_progress`). Replies were being
  generated and none of them received a token for 300 seconds, not counting
  up to 1800 seconds of that silence in which requests waited in the engine's
  queue (people's requests go first, "People first" below). The engine
  answers its health route and generates nothing: look at its journal, at
  `nvidia-smi` and at whether another client is using the engine. When the
  halt says requests waited in the queue for most of the silence, look at who
  is chatting (`vllm:num_requests_waiting` on `/metrics`). Resume tries every
  sample without a completed reply again.
- **The data disk is nearly full** (`disk_low`). The disk that holds
  `QR_EVALS_DATA_DIR` has less than 10 GiB free. See `df -h` and
  `GET /api/admin/users` (the disk each account uses). Make room outside the
  harness: move old bundles and backups to another machine, or grow the
  disk. Never delete a run folder to make room. Resume goes on with what is
  left; on a disk that is still nearly full the run stops again at the
  watchdog's next look. The box watchdog warns at 20 GiB, before a run stops.

A run made before result checks shows no flag counts under "Output health"
and says so. If it is resumed under the current harness, the stop rules
apply to it.

### When the backend stops during a run

A deploy, a restart of the service or a reboot does not abort a run. The
backend pauses every run first, so no new reply starts, and gives the
replies that are in flight `QR_EVALS_SHUTDOWN_DRAIN_S` seconds (60 by default)
to finish. What is still being generated after that is cut and generated
again later. The run is stored as paused, or as waiting for its keys when it
held one, because keys live in memory only. On the run page the host supplies
the key again where asked and presses **Resume**; the server makes a new
readiness check and the run goes on with the samples that have no completed
reply. A run that was launched and not yet started is still started with
**Start** after it has its key again. Only **Abort** on the run page ends a
run for good. When mail is on, the host and the operator get the notice
"interrupted by a restart" once the backend is up again, for a run that was
executing when it stopped.

Pause, resume and restart follow one rule: every phase stores each result
the moment it has it, and a resume asks the stored files what is still to
do. Generation stores each reply with its token records, score and flags;
the judge phase one judgement per reply; the group phase one row per group;
the analysis is computed again from the files. An interruption loses at most
what was in flight, and a resumed run ends with the files an uninterrupted
run would have written. A reply that a crash left without its score is
scored when the run goes on.

A set that was cut is completed in a second sitting, which the schedule
report lists. To keep that from happening, pause the run first and wait until
the run page shows it paused. A deploy and a rollback do not restart under a
run by themselves: they refuse while a run is `running` or `analysing`,
unless they are given `--force` (section 3). A restart of the service by
hand and a reboot ask nobody. Keep `QR_EVALS_SHUTDOWN_DRAIN_S` at least 10 seconds below
`TimeoutStopSec` of `qr-llm-evals.service` (120) for every run that may be
generating at once: systemd kills a service that takes longer, and the runs
it interrupts are then made resumable at the next start.

### One generating run at a time, and the shared cards

The entropy server has two cards, and the quantum replies of a run share
them: of the limit on requests in flight at most half are quantum replies,
and the server gives a new reply the card with the fewest active replies and
keeps it there. Nothing in the harness holds a reply back for a card. What
keeps the load on the cards to what the draw size was measured for is that
one run generates at a time and that readiness is not checked beside it.

**One run generates at a time.** `Start` and `Resume` answer `409` while
another run of the backend is generating, and the message names that run. A
run is generating while it sends replies to the engine. It is not once it is
paused and its replies in flight have finished, and not while it is judging
or computing after its last reply. So to let another run go first, pause the
one that is generating, wait until the run page shows it paused, and start
the other; the paused run is resumed when that one has finished generating.

**A readiness check beside a generating run is refused.** Its probes would
draw from the same cards as the run and measure a busy engine, so the check
of another study answers `409` with the generating run's id and sends nothing
to the engine. Make the check when that run is paused or has finished. The
check that `Start` and `Resume` make for their own run is not affected,
because that run is at rest and no other run generates.

**What the backend cannot hold back.** Two things draw from the same two
cards without the backend knowing:

- **A second backend on the machine.** A pilot instance started by hand from
  a release folder (section 3, "A pilot instance"), with its own port and data
  root, knows nothing of the service's runs. Never
  let the pilot instance generate while a study generates on the service, and
  never the other way round: stop the instance before a study is started, and
  ask each backend whether it is working on a run (`python -m
  qr_llm_evals.preflight --runs` with that backend's environment). A run
  that was generated beside another backend's shared its cards with it. Its
  replies are not marked for that; treat such a run as a trial and run it
  again.
- **People who chat on the shared engine.** Their requests are served from the
  same cards, and a person's draw goes first on a card. Up to four of them run
  beside the study, more wait for a slot and go ahead of research ("People
  first" below). A study's pre-registration names this as a limit of its
  validity. Run a study at a time when the chat is
  quiet if you can choose.

**When a reply falls back.** A reply of a study with a design or a
conditioning block whose own token records show more than 1% of its tokens
drawn from the engine's fallback source is set aside and generated again at
once, on that arm alone, up to three replies for a sample
(`docs/ANALYSIS_PLAN.md`, "Replies with fallback tokens"). The operator does
nothing for it. The run page counts the replies set aside for each arm and
eval, and the analysis has the table `fallback_replies`. Many of them on one
arm stop the run by the entropy rule above; then look at the entropy server
before you resume.

**The entropy server's provenance log must hold the whole study.** Qbert0G
writes one provenance line for every draw it serves, and that line is what
lets a draw be replayed and audited afterwards. It keeps a fixed number of
files (`provenance.keep_files` in `/etc/qbert0g/qbert0g.config.yaml`, 256 MiB
each; the default of four holds about 1.3 million draws) and rotates older
lines away. A study makes one draw for every generated token of an arm that
draws from the entropy server, the quantum arms and the same-route controls
alike, and a few more for the tokens the engine samples past the end of a
reply. The cost planner prints the number for a study file ("draws at the
entropy server"):

```bash
python studies/thesis_prompt_or_physics/battery/plan_costs.py estimate <study file>
```

Before a study is started, compare that number with what the log holds, and
raise `keep_files` first if the study would outrun it (back the config up,
restart the daemon while nothing generates, and check it afterwards). When a
study has finished, copy its provenance files with the run's backup. No
check of the harness compares the two yet: this is the operator's step.

### People first: four spare slots, then the queue

The engine runs the study's streams and four slots more for people:
`SHARED_MAX_NUM_SEQS=16` in `/etc/qr-server/qr-server.env` against
`QR_EVALS_MAX_INFLIGHT=12`. Up to four people's requests start at once beside
the study, and none of the study's replies waits for them. A fifth waits in
vLLM's priority queue (`--scheduling-policy priority`) and takes the next slot
that frees, whoever held it, ahead of research: the harness sends research at
`QR_EVALS_PRIORITY=100`, the chat sends -100 and the API keys -50 to 0, and
lower is sooner. No running reply is stopped or frozen. While people use the
engine every reply in flight is slower alike; a stream of the study whose slot
a person took starts its next reply later.

A supervised session's samples, which a person watches, are sent at
`QR_EVALS_SESSION_PRIORITY` (0 by default), so that person is not behind the
study in the queue either.

**What readiness checks.** It reads the block `engine` of
`GET /health/entropy` (the engine's slots, its queue policy and whether it
freezes) and the KV cache of `GET /metrics` (`vllm:cache_config_info`), and
writes one sentence among the report's warnings for each that does not agree:
a priority of 0 or below, fewer than four slots beyond the study's streams, a
queue that is not `priority`, a freeze that is on, an engine that does not
report the block, a worst case of the study (streams × (its largest token
limit + 500 for a prompt)) above the KV cache, or less than 32,000 tokens left
for people. These are cautions. One setting refuses a start: a
`QR_EVALS_MAX_INFLIGHT` above the slots the engine reports, because the
surplus requests would only wait inside the engine and the two lines would not
have their halves. With the box's numbers (246,813 tokens of KV cache, 12
streams, a largest limit of 16,000) the worst case is 198,000 tokens and
48,813 are left.

**A reply that waits for a slot is not a failed one.** When a stream of the
engine has been silent for its read timeout, the runner asks the engine: while
`vllm:num_requests_waiting` on `/metrics` is above 0 it keeps waiting, under
the limit of `QR_EVALS_FREEZE_MAX_S` (`0`, the default, is no limit). Only
when nothing waits, or the engine cannot be asked for one more read timeout,
does the sample end as a `stream_error`.

**A preempted reply is counted.** When the KV cache runs out, vLLM takes the
reply with the highest priority number (research, never a person's) out of its
batch and adds it again; qr-sampler writes a `resume` row into its token log.
The reply keeps its tokens, and its sampler state is rebuilt. The generation
row counts the rows (`resumes`), the run page counts such samples per arm and
eval, and the run records how far the engine's
`vllm:num_preemptions_total` moved while it generated
(`engine_preemptions`, every reply of the engine, people's too). A health
caution says so. Nothing is excluded or generated again for it.

**The freeze is archived** in qr-sampler and the harness no longer reads it:
no `research_frozen`, no freeze rows, no freeze tables. Readiness cautions if
an engine still reports a freeze on. Do not start the engine with
`--scheduler-cls`.

### Cross-repo readiness dependencies

- **DEP-1**: the per-request token log is written by qr-sampler
  (`qr_sampler.logging.token_log`). To switch it on:
  1. in `/etc/qr-server/qr-server.env` set
     `QR_TOKEN_LOG_DIR=/var/lib/qr-sampler/token-log` and restart
     `qr-sampler-vllm` (its unit's `StateDirectory` creates `/var/lib/qr-sampler`);
  2. in `/etc/qr-llm-evals/qr-llm-evals.env` set `QR_EVALS_TOKEN_LOG_DIR` to the
     same path and restart `qr-llm-evals`.

  The harness only reads the directory; do not give it write access. With the
  directory set, every generation on the engine asks for its log
  (`qr_token_log`; the log is named after `qr_request_id`, which every
  request carries), and readiness reports `tier0_source:
  engine_log` once a probe's file appears. Without the records the acquisition
  path is `api_logprobs`: label it degraded; PIT residuals (T0-a) and
  stream-deviation T4-l are unavailable, not approximated.

  A log file is a few hundred bytes per generated token (the candidate list is
  kept for the first token of a reply only) and is copied into the run's
  token records (`tier0.jsonl.zst`) when the reply finishes, so the engine-side files are
  duplicates afterwards. Remove old ones with a `systemd-tmpfiles` rule on the
  box, for example in `/etc/tmpfiles.d/qr-sampler-token-log.conf`:

  ```
  e /var/lib/qr-sampler/token-log - - - 30d
  ```

  That rule only touches the engine-side directory, never run artifacts.

  A log usually has a few more rows than the reply has tokens: the engine
  samples for a few more steps after the token that ends the reply and
  discards the result. The harness keeps the rows for the reply's tokens.
- **DEP-2**: epsilon-biased seeded PRNG also belongs in qr-sampler. Unsupported
  arms remain unavailable; record the missing positive control in the prereg.
- **DEP-3**: entropy conditioning, the raw references and the resampled
  control are served by Qbert0G and requested through qr-sampler. A study
  with `conditioning.mode: aes128` needs a Qbert0G whose `conditioning`
  section allows `aes128` with the study's key and bits discarded (the
  default section does), and a qr-sampler that knows
  `qr_conditioning_key` and `qr_conditioning_discard_bits`. A raw arm of a
  study with the block sends `qr_reference` (and `qr_entropy_card` when the
  study pins a card); a `frozen` or `sliding` reference needs the serving
  card listed in Qbert0G's `reference.sources` with a version 2 fingerprint
  (Qbert0G's `docs/INSTRUMENT.md`). An arm with the source `prng_resample`
  (a study file names it; the app does not offer it) needs the
  `prng_resample` control in the same file, with its recorded pool, and the
  `qbert_prng_resample` instance in `QR_ENTROPY_SOURCE_INSTANCES` and
  `QR_PREINIT_ENTROPY_SOURCES` of `/etc/qr-server/qr-server.env`.
  qr-sampler's `deployments/qr-server/README.md` describes all of it. Every
  envelope carries `qr_conditioning_mode` (`raw` on every arm that is not on
  the conditioned path of an `aes128` study), so the engine's own default
  mode decides nothing, and every study, raw ones included, needs a
  qr-sampler that knows the key. Readiness sends every arm's real envelope,
  so an engine that lacks any of this refuses the arm there and not in the
  run. An AES-conditioned token reads 16 raw bytes for every 5 it serves at
  the default discard of 88 bits: 81,920 raw bytes for a 25,600-byte draw. The request
  must stay within the entropy key's `max_bytes_per_request` (16,384 by
  default). The harness sends the draw size itself: every envelope carries
  `qr_sample_count` (the study's `draw_bytes`, 25,600 by default, and 10,000
  for a study without the block), so a token draws that many bytes whatever
  the engine's process defaults are, and the engine's environment no longer
  carries `QR_PRESET`. The `creative` profile of a study with the block sends
  no `qr_top_p` (the top-p guard of 0.95 belongs to a study without the block),
  so the qr-sampler preset `creative_sampling` alone decides its truncation.
  Its token log reports each token's `choice_entropy`; a qr-sampler that does
  not yet write it gives runs without the table `tier0_choice_entropy`, and
  nothing else changes.
- **DEP-4**: the checks of the entropy server's route read the engine's token
  log, so they need DEP-1. Readiness probes every arm that draws from the
  entropy server and has something to confirm: a keyed same-route control
  must be served by its control with `keying: seed` (a Qbert0G and a
  qr-sampler of the keyed controls); a conditioned arm's tokens must carry the
  canonical string of the study's block; a raw arm with a `frozen` or
  `sliding` reference is probed once per registered card, pinned, and its
  tokens must carry the fingerprint hash and window the study registers. A
  study with a `prng_uniform` arm also runs the route test: one reply on the
  in-engine `seeded_prng` and one on `qbert_prng_uniform`, with one seed, raw
  and the ideal reference, whose draws must be equal at every token position.
  That needs the `qbert_prng_uniform` instance in `QR_ENTROPY_SOURCE_INSTANCES`
  and `QR_PREINIT_ENTROPY_SOURCES`, bound to a key of Qbert0G's `prng_uniform`
  control. A failed check makes the arm unavailable and the readiness panel
  shows why. What the server computes, how a card is characterised and how
  `u` is recomputed from a token's record is Qbert0G's `docs/INSTRUMENT.md`;
  this guide does not repeat it. Readiness also probes every quantum arm
  once and reads its token rows: each must name a card of the entropy server
  (`dragonfly-0`, `dragonfly-1`) as the source that served the draw and carry
  no keying. A quantum lane of the engine whose key is bound to a
  pseudo-random source fails this check (`quantum_card`) and the arm is
  unavailable. Set `QR_EVALS_MAX_INFLIGHT` to 2 or more for a study with a
  quantum arm (at most half of it are quantum replies), or readiness says that a run of the study will not start, and the run is
  refused when the host starts it.
- **Stop/go**: absent primary measurements or required dependencies require a
  documented protocol decision before preregistration. Never silently count
  missing tests as evidence for a null effect. Do not claim consciousness
  influence, quantum purity percentages, or metaphysical conclusions from
  source labels, model self-report, or a feasibility pilot.

### The engine's components

Three programs have to agree: this harness, qr-sampler inside the engine, and
Qbert0G behind it. Readiness asks the engine what it runs (`GET
/health/entropy`: `sampler_version`, `token_log_version`, `entropy_server`)
after its probes have drawn, and stores the answer in the report as
`components`, so every run's `run.json` says which sampler and which entropy
server it was checked against. Versions are recorded. Two capabilities are
required, and an arm that lacks one is unavailable with the reason:

| The arm's reason says | What is wrong | What to do |
|---|---|---|
| "the engine does not say which token-log layout its qr-sampler writes" | The engine runs a qr-sampler from before December 2026. Its token logs have no header row and a `timestamp_ns` that is not a time of day; the harness refuses to read them. | Deploy the current qr-sampler to the engine (`deployments/qr-server` in its repository) and restart `qr-sampler-vllm`. |
| "writes token logs of layout N; this harness reads 2" | qr-sampler and the harness are not of the same generation. | Deploy the one that is behind. The harness's reader is `tier0/acquire.py` (`SUPPORTED_LOG_VERSIONS`), the sampler's writer `logging/token_log.py` (`TOKEN_LOG_VERSION`). |
| "the engine has not reported its entropy server" | No answer of Qbert0G has reached the engine's quantum lane since the engine started, or Qbert0G is down. | Check `systemctl status qbert0g` and `curl -s http://127.0.0.1:8000/health/entropy`; run readiness again. |
| "the entropy server reports contract level N" | Qbert0G is older than the draw context (a reply's identity, its seed, its card). | Deploy the current Qbert0G. |

Deploy the three in this order: Qbert0G, qr-sampler (restart the engine), the
harness. A harness that is newer than the engine refuses the engine's arms at
readiness; an engine newer than the harness is refused the same way when the
log layout moved. Install qr-sampler with `pip install` at every deploy, also
when it is an editable install: its version string is fixed when it is
installed, and a stale one would be recorded.

qr-sampler's CI has no vLLM, so its tests of the vLLM adapter and scheduler skip
there. Before the engine restarts on a new qr-sampler, run them on the box against
the engine's own vLLM, from the new checkout, with pytest in a side folder so the
engine's environment is not changed:

```bash
/opt/vllm-venv/bin/python -m pip install --target /tmp/qrs-testdeps pytest
cd <the new qr-sampler checkout>
PYTHONPATH=$PWD/src:/tmp/qrs-testdeps CUDA_VISIBLE_DEVICES=""   /opt/vllm-venv/bin/python -m pytest -p no:cacheprovider --basetemp=/tmp/qrs-pytest tests/test_engines
```

A failure there is a vLLM the sampler does not fit: do not restart the engine.

When readiness is run again for a run that already has a report (a resume
after a pause), and the components differ from the ones recorded, the new
report carries a warning that names the change: the replies before and after
were not sampled by the same software. The run may go on; the warning stays
in its record.

## 7. Supervised sessions over days

Schedule observer availability and breaks from measured throughput and chosen
display mode, not just GPU throughput. The initial budget assumed roughly 30
observer-hours single-stream, or 8 hours with four tiled streams; these are
planning estimates and four-stream capacity is not guaranteed by a three-slot
harness cap. Share a calendar schedule outside the harness; it never launches
sessions automatically.

1. Obtain consent and pre-questionnaires from pseudonymous observers. Protect
   the host token separately from the public observer join code.
2. Briefing then intention time (default 3 minutes), followed by an explicit
   host **Start**. Timers may go negative without initiating generation.
3. Plan 30-minute sessions with 10-minute breaks and 30-second refocus, adapting
   the schedule to people. Stop dispatch near the boundary and let in-flight
   generations finish; a modest overrun is expected. Only host **Resume**
   returns the session to running. Collect post-questionnaires per session.
4. At day end, pause at a completed-generation boundary. Keep the same frozen
   study and run across days; verify persisted progress before continuing.
   Browser disconnect does not stop the server-side run. Following a backend
   restart, re-enter BYO keys when `needs_keys` is shown and explicitly resume
   (a run launched without keys is shown as `paused` and is resumed directly);
   inspect incomplete/tainted records instead of rerunning paid samples blindly.
   A result check that stops the run ends the sitting at its boundary, as a
   host pause does; see "When a check stops a run" in section 6.

## 8. Maintenance, backups, and rollback

Operator tooling that launches with a bare key, such as `scripts/smoke.py
--live` with `--launch-key-file`, is refused while
`QR_EVALS_ALLOW_KEY_LAUNCH=0`. Set it to `1` for the acceptance window,
restart, run the check, then set it back and restart again.

### Saved judge keys

A user may save his Anthropic key on his account, so a launch judges with it without
the key being pasted again: the launch dialog has a box "Save this key for future
runs" (off by default), and the account page shows the saved key by its fingerprint
and last four characters, with "Replace" and "Delete". `accounts.sqlite` holds
only AES-GCM ciphertext, bound to the account; the plaintext exists only in memory,
in the secrets of the run that uses it.

The ciphertext is opened with a server key in a file of its own, named by
`QR_EVALS_KEY_ENCRYPTION_FILE` (`.\infra\ENV_REFERENCE.md`). `scripts/deploy.sh`
makes it the first time the setting names a file that is missing, and checks its
mode at every deploy. To make it by hand:

```bash
sudo install -d -o root -g qr-llm-evals -m 0710 /etc/qr-llm-evals-saved-keys
sudo sh -c 'umask 077; openssl rand -hex 32 > /etc/qr-llm-evals-saved-keys/server-key'
sudo chown root:qr-llm-evals /etc/qr-llm-evals-saved-keys/server-key && sudo chmod 0640 /etc/qr-llm-evals-saved-keys/server-key
```

The folder is deliberately not one the nightly backup copies: a backup then never
holds the key beside the ciphertext. If the file is lost or replaced, nothing else
breaks: a launch with a saved key is refused with "save it again", and each user
saves his key again on his account page. Without the setting the feature is off and
the web app does not offer it.

### Daily backup of accounts and configuration

`accounts.sqlite` cannot be rebuilt: unlike `index.sqlite` it is not derived
from the artifacts, and losing it loses every account, quota and usage record.
Install the daily backup once:

```bash
sudo install -o root -g root -m 0755 infra/qr-llm-evals-backup.py /usr/local/sbin/qr-llm-evals-backup
sudo install -o root -g root -m 0644 infra/qr-llm-evals-backup.service \
  infra/qr-llm-evals-backup.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qr-llm-evals-backup.timer
sudo systemctl start qr-llm-evals-backup.service     # take the first one now
sudo ls -l /var/backups/qr-llm-evals
```

Every night at 03:30 it writes these files to `/var/backups/qr-llm-evals`
(root only) and keeps the newest 60 of each:

- `accounts-<UTC>.sqlite`: a copy taken with SQLite's online backup API, so
  the service keeps running, and checked with `PRAGMA integrity_check`.
  `accounts-pilot-<UTC>.sqlite` (the pilot instance's, when there is one) and
  `qbert0g-<UTC>.sqlite` (the entropy server's key database) are taken the
  same way.
- `etc-<UTC>.tgz`: `/etc/qr-llm-evals`, `/etc/qr-llm-api`, `/etc/qr-server`
  and `/etc/qbert0g` (environment files, the tunnel token, key digests, the
  engine's and the entropy server's settings).

It also copies the entropy server's provenance log
(`/var/lib/qbert0g/provenance.jsonl` and its rotated files, which say which
device served each draw) into `provenance/`, under the same rule as the runs:
appended, never cut, nothing removed.

`accounts-latest.sqlite` and `etc-latest.tgz` point at the newest pair. Like
the watcher, these files are copied, not linked into the release.

The script needs only the system's Python and nothing of a release, so it
runs whatever release is current. Its parts are independent: when one fails
(a database that does not pass its check, a file that cannot be read), the
others still run, the job ends with exit code 1 and names the part, and the
box watchdog reports the failed unit. Read what a night did with:

```bash
sudo journalctl -u qr-llm-evals-backup.service -n 20 --no-pager
```

A backup on the same disk does not survive losing the box. Pull the newest
pair to another machine regularly and compare checksums:

```bash
f=$(ssh qr 'sudo readlink /var/backups/qr-llm-evals/accounts-latest.sqlite')
ssh qr "sudo cat /var/backups/qr-llm-evals/$f" > "$f"
ssh qr "sudo sha256sum /var/backups/qr-llm-evals/$f"; sha256sum "$f"
```

The off-box copy holds password hashes, key digests and, in the `etc`
archive, the tunnel token: keep it private and out of any repository.

To restore accounts, stop the service, put the backup in place with the
service user as owner, and start again. The current database and its `-wal`
and `-shm` files are moved aside first, never deleted:

```bash
sudo systemctl stop qr-llm-evals.service
sudo install -d -o root -g root -m 0700 /var/backups/qr-llm-evals/replaced-<UTC>
sudo mv /var/lib/qr-llm-evals/accounts.sqlite* /var/backups/qr-llm-evals/replaced-<UTC>/
sudo install -o qr-llm-evals -g qr-llm-evals -m 0600 \
  /var/backups/qr-llm-evals/accounts-<UTC>.sqlite /var/lib/qr-llm-evals/accounts.sqlite
sudo systemctl start qr-llm-evals.service
```

### Notices by mail and the box watchdog

The harness tells people by mail when a run needs them. Two things send
mail:

- **The backend**, about a run: when a check or the watchdog stops it, when
  it completes, when it stops for a missing key, when it ends on an error
  nobody expected, when it is paused because the account's token quota is
  used up, and at startup for every run that was running when the backend
  last stopped. A notice goes
  to the operator (`QR_EVALS_ADMIN_EMAIL`) and to the address of the account
  that launched the run, if that account gave one on its Account page
  (`POST /api/me/email`). The address gets no confirmation message.
- **The box watchdog**, about the machine: a timer runs
  `python -m qr_llm_evals.notify watch` every two minutes. One pass looks at
  the harness (`GET /api/health`), the engine (`GET /health`), the engine's
  entropy check, the units in `QR_EVALS_WATCH_UNITS` (a unit that failed, or
  a service that is not running) and the free space of the data disk (a
  warning below 20 GiB). A check that fails in two passes in a row is an
  incident: the operator gets one mail when it begins and one when it is
  over. What was reported is kept in `/var/lib/qr-llm-evals-watch/state.json`.
  The watchdog only reads and reports: it restarts nothing, resumes nothing
  and deletes nothing.

Nothing depends on a mail. A mail that cannot be sent is logged
(`notify.retry`, `notify.failed`), tried again after 30 seconds, 2 minutes,
10 minutes, 30 minutes and 1 hour, and then given up; the run page shows
what became of each notice of a run. Notices that were waiting when the
backend stops are not sent; the restart sends its own.

**The relay.** The box runs no mail server. Mail is handed to the SMTP
endpoint of a transactional mail service over an encrypted connection:
port 587 with STARTTLS, or port 465 with TLS from the start. A server that
offers no encryption is refused.

1. Create an account at the mail service and verify the sender's domain
   there (the service gives the DNS records, SPF and DKIM, to add for
   `entropic.science`). Without a verified domain the service refuses the
   sender address.
2. Create the SMTP credential. At Resend, create an API key with the
   permission "Sending access": the SMTP host is `smtp.resend.com`, the user
   is the word `resend` and the password is the API key. At Brevo, open
   "SMTP & API", tab "SMTP", and generate an SMTP key: the host is
   `smtp-relay.brevo.com`, the user is the login shown on that page and the
   password is the SMTP key.
3. Put the password in a file that root owns and the service group reads.
   It goes into no environment file, and the harness reads it only at the
   moment it sends a mail. The folder `/etc/qr-llm-evals` is `0710
   root:qr-llm-evals`: the service user may pass through it to the file it
   names, but cannot list what else is there (the environment file, `0600
   root`, stays root's). A folder without the group's `x` bit hides the file
   from the service, and the mail then fails at the first notice; that was
   the case on the box until 13 December 2026.

   ```bash
   sudo install -d -o root -g qr-llm-evals -m 0710 /etc/qr-llm-evals
   sudo install -o root -g qr-llm-evals -m 0640 /dev/null /etc/qr-llm-evals/smtp-password
   sudoedit /etc/qr-llm-evals/smtp-password      # paste the key, one line, save
   sudo chown root:qr-llm-evals /etc/qr-llm-evals/smtp-password && sudo chmod 0640 /etc/qr-llm-evals/smtp-password
   sudo ls -ld /etc/qr-llm-evals /etc/qr-llm-evals/smtp-password   # drwx--x--- and -rw-r-----, root qr-llm-evals
   ```

   A password file that every user can read is refused. With mail on,
   `scripts/deploy.sh` refuses to deploy (before it builds anything) and
   `python -m qr_llm_evals.preflight`, so also the unit's start, refuses when
   the service user cannot read the file or everyone can; both name the two
   commands above. They look at the file's mode, never at its content. To rotate the key,
   replace the content of the file: the next mail uses it, without a restart.
4. Add the settings to `/etc/qr-llm-evals/qr-llm-evals.env`
   (`.\infra\ENV_REFERENCE.md`, "Notices by mail and the box watchdog"):

   ```
   QR_EVALS_MAIL_ENABLED=1
   QR_EVALS_SMTP_HOST=smtp.resend.com
   QR_EVALS_SMTP_PORT=587
   QR_EVALS_SMTP_USER=resend
   QR_EVALS_SMTP_PASSWORD_FILE=/etc/qr-llm-evals/smtp-password
   QR_EVALS_MAIL_FROM=evals@entropic.science
   QR_EVALS_ADMIN_EMAIL=jachym@entropic.science
   ```

   These are the decided settings, and `infra/qr-llm-evals.env.example`
   carries them commented out.

   With `QR_EVALS_MAIL_ENABLED=1` and one of the host, the sender or the
   operator's address missing, the backend refuses to start and names the
   variable.
5. Send one test mail as the service user, then restart the backend at a
   time when no run is running (a restart interrupts a run):

   ```bash
   sudo systemd-run --quiet --wait --pipe --collect \
     -p User=qr-llm-evals -p Group=qr-llm-evals \
     -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \
     -p EnvironmentFile=/opt/qr-llm-evals/current/release.env \
     /opt/qr-llm-evals/current/.venv/bin/python -m qr_llm_evals.notify test
   sudo systemctl restart qr-llm-evals.service
   ```

   The command prints `sent to <address>`, or `not sent:` with the step that
   failed and the class of the error (`connect`, `login`, `send`,
   `password file`). It prints nothing the mail service answered and never
   the password.

**The timer.** `scripts/deploy.sh` installs `qr-llm-evals-watch.service` and
`qr-llm-evals-watch.timer` as links through `/opt/qr-llm-evals/current`, like
the API unit, and enables the timer; they move with every release. To look:

```bash
systemctl list-timers qr-llm-evals-watch.timer
sudo journalctl -u qr-llm-evals-watch.service -n 20 --no-pager
sudo cat /var/lib/qr-llm-evals-watch/state.json
```

One pass prints `in order`, or one line for each check that fails. With mail
switched off the passes still run and write to the journal. The watchdog
uses the same relay as the backend, so it cannot report that the relay
itself, the box or its network is down: for that, watch
`https://evals-api.entropic.science/api/health` from another machine.

### Backup of run artifacts

The same nightly job copies the run artifacts (samples, token records, judge
rows; everything under `studies/` and `_quarantine/`) of two data folders:

| Data folder | Copy |
|---|---|
| `/var/lib/qr-llm-evals` (the service) | `/var/backups/qr-llm-evals/runs/` |
| `/var/lib/qr-llm-evals-pilot/data` (a pilot instance started by hand) | `/var/backups/qr-llm-evals/runs-pilot/` |

A data folder that is not there is skipped. Files only ever arrive in a copy:
nothing is deleted from it, so a run removed or quarantined in the live data
by mistake is still there. What happens to a file that changed since the last
night depends on what it is:

- A file of JSON lines (`*.jsonl`: replies, scores, judge rows) is only ever
  appended to, and so is the file of token records (`tier0.jsonl.zst`: JSON
  lines in zstd frames, one frame appended for each reply). The job compares
  the copy with the start of the live file, byte for byte, and when they are
  equal it appends the new bytes to the copy. A token file that grows for
  weeks therefore costs its own size once.
- Any other file, and a file of JSON lines whose copy is **not** the start of
  the live file (it was rewritten, cut short or damaged), replaces its copy,
  and the copy's previous version is first moved to
  `runs/changed-<UTC>/`. A damaged file can therefore not silently replace a
  good copy. `run.json` of a run that is going on is such a file, and adds one
  small version per night.

A temporary file (`*.tmp`) is left out, and a file that disappears while it
is read is skipped; both are normal while a run writes. The job never removes
a `changed-<UTC>` folder. Once a study is finished and pulled off the box, an
operator may remove old ones by hand.

The copy never fills the disk: the job writes no file that would leave less
than 50 GiB free on the disk of `/var/backups/qr-llm-evals`, which is the
disk the runs write to. It then fails with the numbers in the journal, the
watchdog reports it, and the runs go on. Free space, or move the copy to
another disk, and start the job again.

`index.sqlite` is not copied: it is rebuilt from the run folders (see
"Restoring run artifacts" below). The built bundles under `_cache/` are not
copied either; a bundle is built again when it is asked for.

This copy sits on the same disk as the data. It guards against a mistake, not
against losing the disk. Pull it to another machine, together with the
accounts database, with the script in the repository:

```bash
mkdir -p ~/Backups/qr-llm-evals && cd ~/Backups/qr-llm-evals
bash /path/to/qr-llm-evals/scripts/pull-backup.sh --runs
```

It downloads the newest accounts database and configuration archive and checks
their SHA-256 against the box, then downloads one `runs-<UTC>.tar.gz` with
every run and checks that the archive reads back and holds at least as many
files as the box reported. Without `--runs` it pulls only the first two. It
changes nothing on the box. Do this after the pilot, after the full run, and
before any maintenance on the box.

Two options make the download smaller. `--study <study_id>` takes the runs of
one study. `--slim` leaves out the token records (`tier0.jsonl.zst`, and
`tier0.jsonl` of a run made before December 2026) and every `*.eval`, which are
most of the bytes, and names the archive `runs-slim-…`. A slim archive is not
a backup of the study: the outcomes computed from the token records cannot be
reproduced from it. Use it to work on the scores of a run on another machine,
and keep a full copy as well. `--pilot` takes the runs of the pilot instance
(`runs-pilot/` on the box) instead of the service's, in an archive named
`runs-pilot-…`; it combines with the other two.

The same job copies the files an operator placed by hand in the asset store
(`/var/lib/qr-llm-evals-assets/operator/`) to
`/var/backups/qr-llm-evals/assets-operator/`. The rest of the asset store is
not backed up: `python -m qr_llm_evals.assets fetch` downloads it again from
the pinned sources.

### Restoring run artifacts

To put a study back from the copy on the box, or from an unpacked
`runs-<UTC>.tar.gz`, stop the service, copy the study's folder into the data
folder with the service user as owner, write the index again and start. A
folder that is in the way is moved aside first, never deleted. With
`<study_id>` the name of the folder under `studies/`:

```bash
sudo systemctl stop qr-llm-evals.service
# Only if the study is still in the live data and is to be replaced:
sudo install -d -o root -g root -m 0700 /var/backups/qr-llm-evals/replaced-<UTC>
sudo mv /var/lib/qr-llm-evals/studies/<study_id> /var/backups/qr-llm-evals/replaced-<UTC>/
# Put the copy in place:
sudo cp -a /var/backups/qr-llm-evals/runs/studies/<study_id> /var/lib/qr-llm-evals/studies/
sudo chown -R qr-llm-evals:qr-llm-evals /var/lib/qr-llm-evals/studies/<study_id>
# Write the index rows of every study and run from the folders:
sudo systemd-run --quiet --wait --pipe --collect \
  -p User=qr-llm-evals -p Group=qr-llm-evals \
  -p EnvironmentFile=/etc/qr-llm-evals/qr-llm-evals.env \
  -p EnvironmentFile=/opt/qr-llm-evals/current/release.env \
  /opt/qr-llm-evals/current/.venv/bin/python -m qr_llm_evals.store reindex
sudo systemctl start qr-llm-evals.service
```

The run pages list a run from the index, so without the `reindex` step a
restored run is on the disk and on no page. The command reads the run folders
and writes only `index.sqlite`; it prints how many runs it indexed, names a
run whose `run.json` it cannot read, and leaves that folder as it is. Running
it again changes nothing. After losing the whole data folder, restore
`accounts.sqlite` (above) and every study the same way; one `reindex` at the
end covers them all.

A restored run comes back in the state its `run.json` had on the night of the
copy. If that state is `running`, the backend marks it at its start as
interrupted, as after any restart, and its host resumes it. What the run
stored after the copy was taken is not in the restored folder.

A file of JSON lines in the copy can end in the middle of a line when the run
was writing while the copy was taken. The harness reads such a file up to its
last complete line.

### Analysing without a download

A complete run is analysed on the server, where every file is: the host
presses "Analyse on the server" on the run page (`POST /runs/{id}/analyse`),
and the study page shows the tables. On a paused or aborted run the same
page offers "Analyse what is stored (partial)". That computes the tables from
the replies stored so far and leaves the run in its state, so a paused run
can be resumed afterwards. A partial analysis is not a result: the study
page shows it under a warning, every table and figure of it says so, a
designed study's verdicts are "Not confirmatory", and no summary is written
(`docs/ANALYSIS_PLAN.md`, "Partial analysis of a run that did not complete"). A study can also be downloaded without
its token records, from the run page, the study page or
`GET /studies/{id}/bundle.tar.zst?parts=slim`. On such a bundle
`battery_report.py` and `plan_costs.py calibrate` run as on a complete one,
and an analysis has no value for the evals on the token stream and the evals
that guess the source of a reply. `thesis_report.py` reads the token records,
so run it on the server or on a complete bundle.

Disk space: the admin page shows the free space on the data volume and the
space each account's runs use. A full thesis run is a few gigabytes; the copy
doubles that.

Nearly all the bytes of a run are its token records (`tier0.jsonl.zst`): about
70 bytes for each generated token (68 measured on the canary of December 2026;
the plain lines of a run made before that took 435).

Memory of an analysis: an analysis loads the token records of its run and
holds about 150 bytes a token (115 to 144 measured). While the test on token
sequences runs it also holds the padded sequences twice: four bytes for each
reply times the tokens of the longest reply. Measured on a run of 40 million
tokens in six arms (29,400 replies, the longest of 16,000 tokens): 2.7 GB of
token records on disk, 12 minutes to load them, 4.5 GB held and 8.6 GB at the
peak. The server has about 14 GB free while the engine runs. Analyse a run
that needs more while the engine is stopped, or on another machine from the
complete bundle.

### Maintenance

Pause active runs at generation boundaries before maintenance; a deploy and a
rollback refuse while a run is worked on (section 3). For the run
artifacts, stop the harness while copying the data tree, or coordinate an
artifact snapshot with a paused run. Encrypt backups, restrict access, test
restores offline, and record commit/schema versions. Never delete paid-for artifacts; use quarantine
or withdrawal labels. Neither deployment nor rollback removes data. A deploy
removes old releases, which hold code and no data (section 3, "Later
releases"); a rollback removes none.

```bash
# On your machine: the box goes back to its previous release, then the web app follows.
bash scripts/release.sh --rollback
# Or by hand: on the box, from the reviewed checkout, after checking backup/schema
# compatibility, and then `bash scripts/release.sh --web` on your machine.
sudo bash scripts/rollback.sh
curl --fail --max-time 10 http://127.0.0.1:8830/api/health
```

Rollback preflights `previous`, flips it into `current`, restarts, and verifies
its exact commit. Success makes the old current the new previous, so a second
rollback toggles back. Failure attempts to restore the original current and
returns nonzero; inspect the journal even if restoration succeeds. Like a
deploy it refuses while a run is worked on, unless it is given `--force`.
Configuration,
data schema, and Cloudflare dashboard settings are **not** rolled back. Apply
reviewed environment changes separately and only use compatible code releases.

Do not roll back to a release from before the result checks while runs made
with the checks must stay readable. Such a run has `checks_version` (and,
after a stop, `halts`) in its `run.json` and `status` on its judge rows. A
release from before the checks does not know these fields and refuses to
load the run. The files are not changed by a rollback, so the run is
readable again once a release with the checks is current.
The web app follows a rollback when it is made with `scripts/release.sh
--rollback`, or with `--web` afterwards: the branch `release` moves back to
the commit the box runs and Cloudflare builds it. To take only the web app
back, roll the Worker back to a previously validated version in its
Deployments tab, then recheck browser/API contract compatibility; the next
release replaces that choice. No deployment script publishes
DNS changes or spends study tokens beyond preflight/health probes.
