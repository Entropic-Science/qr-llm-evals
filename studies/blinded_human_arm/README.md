# Study: blinded human-arm QRNG vs PRNG interaction study

The *subjective* arm of the site idea
[Blinded study: QRNG- vs PRNG-sampled LLM interactions](https://entropic.science/labs/ideas/blinded-qrng-prng-llm-study)
(Jachym Fibir, approved 2026-05-10). This folder holds the study design that the
idea lists as missing: the questionnaire instrument, the pre-registration
skeleton, the blind-assignment tool, the analysis plan, the consent and
recruitment documents, and the chat-surface wiring contract.

This is a **proposal branch**, not a launched study: nothing here has been
frozen, and the study must not recruit until its `PREREG.md` is hashed and
committed, in the spirit of the harness's pre-registration gate.

## How it relates to the machine-side study

`thesis_prompt_or_physics/` asks whether the sampling source changes what the
*model* does. This study asks whether it changes what a *person experiences*.
Both share the arm discipline: identical prompts, wrappers, guardrails and
decoding parameters, the arms differing only in the source of the bytes — and
both treat "the arms really were different" as an audited fact, not an
assumption:

- the harness side proves it with the entropy-lane integrity card and Qbert0G
  `fleet_audit` (qr-sampler's own learnings note: *"not a fallback" is not
  "from a card"*);
- this side proves it with a published HMAC commitment of the session→arm
  assignment (`blind_assignment.py`) and by reading the entropy status and
  token logs after every session (`CHAT_SURFACE.md`).

## Contents

| File | What |
|---|---|
| `PREREG.md` | Pre-registration skeleton; hypotheses, primary outcome, exclusions, power — must be hashed before recruitment opens |
| `questionnaire.yaml` | The per-session instrument: Likert items, free-text, manipulation and attention checks |
| `blind_assignment.py` | Stdlib-only tool: generates the counterbalanced session→arm schedule, publishes an HMAC commitment, audits the log against it (`--selftest`) |
| `ANALYSIS_PLAN.md` | Primary/secondary outcomes, tests, blinding-integrity gate, exclusion rules |
| `CONSENT.md` | Consent flow and data-minimization contract |
| `RECRUITMENT.md` | Recruitment plan and sample-size justification |
| `CHAT_SURFACE.md` | Chat UI wiring: two arms behind one interface, arm-parity checklist, logging contract |

## Status

- Design: drafted 2026-12-22, awaiting maintainer and idea-author review.
- Not pre-registered; not recruited; no data.
