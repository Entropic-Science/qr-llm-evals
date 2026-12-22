# Pre-registration — blinded human-arm QRNG vs PRNG study

Status: **draft — not yet frozen.** Recruitment must not open until this file,
`questionnaire.yaml` and the commitment digest from `blind_assignment.py
generate` are committed and their SHA-256 recorded below and in the study
issue. After the freeze, no change to hypotheses, primary outcome, exclusions
or analysis; amendments only as dated, committed addenda.

```
prereg_sha256: <fill at freeze>
commitment_digest: <from commitment.json at freeze>
freeze_date: <fill at freeze>
```

## Question

Does the physical source of the bytes driving token sampling change how a
human experiences a conversation with an LLM, holding prompts, wrapper,
guardrails, decoding parameters and model weights fixed?

## Hypotheses

- **H1 (primary, directional):** sessions served by the QRNG arm score higher
  on the composite subjective-experience index (defined in ANALYSIS_PLAN.md)
  than the PRNG arm.
- **H2 (secondary, exploratory):** the QRNG arm produces more free-text
  surprise mentions than the PRNG arm.
- **H0 discipline:** a null result is a result; this study has no intention of
  re-running until "significant".

## Design

- Within-subject: each participant completes one QRNG and one PRNG session in
  counterbalanced order (blocks of 4, `blind_assignment.py`).
- Model, system prompt, refusal policy, sampling temperature and top-p are
  byte-identical across arms (CHAT_SURFACE.md parity checklist); arms differ
  only in the entropy source feeding sampling.
- Single-blinded: participants unaware of arm; the session runner who
  launches chats is scripted (`blind_assignment.py` schedule), so no human
  chooses which arm a session gets.

## Primary outcome and analysis

Composite index and tests: see ANALYSIS_PLAN.md. Paired design; primary test
paired (Wilcoxon as the registered robustness check), alpha two-sided .05 on
H1's direction decided before freeze per the directional hypothesis above.

## Sample size

Paired design, alpha .05 two-sided, power .80: n=50 pairs for Cohen's d=0.4
(normal approximation; 52 for Wilcoxon's ~5% efficiency loss), n=88 pairs for
d=0.3, n=32 pairs for d=0.5. Registered target: **64 pairs** (power .85 at
d=0.4 with a margin for exclusions).

## Exclusions

Fixed before freeze; see ANALYSIS_PLAN.md (attention-check blank, duplicated
sessions, blinding-integrity audit failure — the latter removes the whole
session pair, not one side).

## Blinding integrity

`blind_assignment.py verify` and `audit` are run before analysis; a failed
audit stops the analysis and is reported. The entropy status and token logs
back every session's claimed source (qr-sampler learnings: "not a fallback"
is not "from a card").
