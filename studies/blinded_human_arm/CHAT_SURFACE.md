# Chat-surface wiring and arm-parity contract

The idea's missing piece #1 ("chat surface") and #2 ("blinding +
counterbalancing") meet here: one UI, two sampler configs, scripted sessions.

## Minimal build

- **Front end:** any stateless chat webapp (the idea suggests Open WebUI)
  pointed at **two** vLLM endpoints on one box:
  - `arm-qrng`: vLLM with the org `qr-sampler` entropy lane enabled
    (QRNG entropy source; `QR_ENTROPY_STATUS_FILE` set);
  - `arm-prng`: same vLLM with the qr-sampler lane **still enabled but in
    its PRNG control mode** — same conditioning pipeline, draw size and
    amplifier stage as the QRNG arm — fed by the per-session `control_seed`
    from `blind_assignment.py`. Only the *source of the bytes* differs.
    Turning the sampler off entirely would change the sampling pipeline as
    well as the entropy source and confound the source-only comparison; the
    harness enforces the same discipline (shared conditioning/draw-size in
    `backend/src/qr_llm_evals/models/envelope.py`).
- **Session runner:** a ~50-line script that reads `schedule.jsonl`, starts
  the next session against the right endpoint, injects the fixed opening
  prompt, and after the session appends the served-log line
  `{session_id, served_arm, entropy_source, participant, period}` —
  `entropy_source` taken from the **per-request token log** (each token line
  records the entropy lane actually used: card draw / fallback / PRNG mode,
  with the seed), filtered to that session's request ids — **not** from a
  process-wide `GET /health/entropy` snapshot or the config the runner
  intended to use. A healthy status endpoint cannot establish provenance for
  individual replies: any single token may have come from a fallback or an
  off-card draw even while the endpoint reports a healthy QRNG (this is
  exactly the per-token distinction the eval harness's result-check
  detectors make). If the per-request records disagree within a session, the
  runner writes the disagreeing set and `blind_assignment.py audit` fails the
  session. That distinction is qr-sampler's own lesson: "not a fallback" is
  not "from a card." **Implemented:** `runner/session_runner.py` (serve +
  questionnaire commands, `--selftest` runs a whole crossover cohort against
  an in-process stub and proves the audit catches relabelling; see
  `runner/README.md`).

## Arm-parity checklist (must hold; the checklist goes in the freeze hash)

1. identical model weights and version tag on both endpoints;
2. identical system prompt, refusal policy and guardrail layers — AI60's
   refusal-ladder concept applied: guardrail variance across arms would
   confound everything downstream;
3. identical sampling parameters (temperature, top-p, max tokens); only the
   entropy source differs;
4. identical conversation scaffold (same opening prompt, same topic card);
5. both endpoints log tokens; QRNG endpoint additionally maintains the entropy
   status file and Qbert0G entropy dumps for the study window, so the
   integrity spot-check in ANALYSIS_PLAN.md is possible after the fact;
6. UI shows no distinguishing chrome (same model name for both arms — a
   single display name like "entropic-demo").

## Operational traps (from qr-sampler's December learnings)

- run `pip install` at every deploy; the sampler package is not vendored;
- the test suite writes status files at default paths — set
  `QR_ENTROPY_STATUS_FILE=` and `QR_SAMPLER_PERF_FILE=` empty when running
  tests on a runner box, or they clobber the study's status files;
- the token log restarts when a request id is reused — session ids must be
  unique (the sNNNN scheme guarantees this);
- timestamps in logs are wall-clock; the runner records its own UTC too.

## Why not build the UI in this PR

A chat front end is org-scope architecture and belongs to the idea author's
call; the durable contribution is the **contract above plus the runner and
assignment tooling**, which any front end can satisfy. Once maintainers pick
a surface, the runner script is the glue to land with it.
