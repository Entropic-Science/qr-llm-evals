# Chat-surface wiring and arm-parity contract

The idea's missing piece #1 ("chat surface") and #2 ("blinding +
counterbalancing") meet here: one UI, two sampler configs, scripted sessions.

## Minimal build

- **Front end:** any stateless chat webapp (the idea suggests Open WebUI)
  pointed at **two** vLLM endpoints on one box:
  - `arm-qrng`: vLLM with the org `qr-sampler` entropy lane enabled
    (QRNG entropy source; `QR_ENTROPY_STATUS_FILE` set);
  - `arm-prng`: same vLLM, entropy lane off, stock PRNG sampling with the
    per-session `control_seed` from `blind_assignment.py`.
- **Session runner:** a ~50-line script that reads `schedule.jsonl`, starts
  the next session against the right endpoint, injects the fixed opening
  prompt, and after the session appends the served-log line
  `{session_id, served_arm, entropy_source}` — `entropy_source` taken from
  `GET /health/entropy` / the entropy status file, **not** from the config
  the runner intended to use. That distinction is qr-sampler's own lesson:
  "not a fallback" is not "from a card".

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
