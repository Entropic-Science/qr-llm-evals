# Session runner (pilot-grade)

`session_runner.py` is the runner the CHAT_SURFACE minimal-build calls for:
it reads the committed `schedule.jsonl`, serves one session against the
endpoint for the scheduled arm, and appends the served-log line that
`blind_assignment.py audit` validates. Stdlib-only.

- **Provenance is per-request**: `entropy_source` is aggregated from the
  serving API's per-request `X-QR-SOURCE` header (qr-llm-api stamps
  provenance on every response), never from `/health/entropy`. If the
  per-request values disagree inside one session the runner records
  `entropy_source: null` + `provenance_disagreement: [...]` and the audit
  fails the session.
- **PRNG arm parity**: the scheduled `control_seed` rides to the PRNG
  endpoint as `llm_xargs.seed` — same sampler pipeline, only the byte
  source differs.
- **Modes**: interactive (participant types at the terminal) or scripted
  (`--transcript`, one JSON string per line) for pilots and `--selftest`.
- **Reuse guard**: a session id already in `served_log.jsonl` is refused.

Example (QRNG endpoint on the qr-server box, see CHAT_SURFACE.md):

```
python session_runner.py serve \
  --outdir ../assignments-2026-12 \
  --session-id P1-S2 \
  --endpoint-qrng https://qr.example/v1 \
  --endpoint-prng https://qr.example/v1 \
  --prompts prompts.example.json
python session_runner.py questionnaire --outdir ../assignments-2026-12 --session-id P1-S2
```

`python session_runner.py --selftest` runs a whole two-participant crossover
cohort against an in-process stub API and proves the served log audits clean
and a relabelled log gets caught.

Not yet wired: OAuth/auth for the hosted surface, per-session rate limits,
and the OWUI embedding described in CHAT_SURFACE.md — a hosted deployment
should front this runner or mirror its served-log format exactly.
