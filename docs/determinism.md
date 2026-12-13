# Determinism in the evaluation harness

Determinism is not a single switch. It is a measured property of a complete serving
envelope: model weights, software and hardware, engine flags, prompt bytes, sampling
configuration, entropy source, and request scheduling. The harness records the tier it
actually observes; it does not turn an operator claim into a guarantee.

The purpose of a deterministic control is narrow and scientific: replaying the seeded
pseudo-random arm should isolate the entropy stream from other sources of variation. A
quantum-random arm is intentionally not seed-reproducible, but its recorded draws can be
replayed after the fact.

## The four reported tiers

| Tier | Meaning | What may still vary |
|---|---|---|
| `none` | No replay guarantee was requested or established. | Logits, entropy, scheduling, and output tokens. |
| `sampling_deterministic` | For a fixed prompt and derived seed, qr-sampler supplies the same counter-based pseudo-random draw at each token position. | Engine logits may change with batching, cache history, or load, so a changed probability boundary can still change a token. |
| `serialized_replay` | Sampling is deterministic and the operator runs a serialized, pinned replay configuration. Identical requests are expected to replay on that deployment. | Changes to the software/hardware envelope; it is not a concurrent-load guarantee. |
| `load_invariant` | Sampling is deterministic and the forward pass uses verified batch-invariant kernels, so the same request replays while unrelated traffic changes. | Changes outside the frozen envelope and intentionally variable telemetry. |

These tier names are claims with evidence, not quality scores. `sampling_deterministic`
is useful even when it is not bit-reproducible under load: it establishes that the PRNG
stream itself is not being consumed in scheduler-dependent order.

## What the harness measures and records

The harness derives each PRNG request seed from `(study seed, card id, prompt id, epoch)`.
It sends the fixed sampler envelope, pairs matching prompt/epoch samples across arms, and
records the model, sampler settings, source provenance, derived seed, engine health,
fallbacks, and achieved determinism tier. It tests replay where the deployment exposes a
replay check. Any fallback taints provenance; pseudo-random output is never labelled
quantum.

For QRNG, reproducibility means **record-and-replay of the consumed entropy stream**, not
regenerating fresh quantum measurements. A replay can test the pipeline, but the replayed
run is not a new quantum-random observation.

The current hybrid-attention checkpoint cannot use vLLM's batch-invariant mode. The normal
deployment can therefore establish `sampling_deterministic`; a separately configured,
serialized deployment may establish `serialized_replay`. The preregistration and results
must state the tier achieved at run time rather than promising `load_invariant` in advance.

## The amplifier's reference, and why a study pins it

Every token's uniform number is `u = Φ((M − μ) / (σ / √n))`: `M` is the mean of
the `n` bytes drawn for the token, and `μ` and `σ` are the mean and the
standard deviation of one byte under the null hypothesis that the bytes are
uniform. For a byte, which takes the 256 values 0 to 255, these are 127.5 and
`√((256² − 1) / 12)` = 73.90027063549903.

Until December 2026 qr-sampler's default for `σ` was `255 / √12` = 73.612, the
value of a continuous uniform number between 0 and 255. It is 0.39% too small.
Every `z` was therefore 0.39% too large, and `u` fell slightly too often near
0 and 1: on AES-conditioned bytes, which are uniform, the standard deviation
of `z` measured 1.004 on the box. The error was the same in every arm, so a
comparison between arms was not biased by it. But a one-sample test of
uniformity on the published `u` values would reject at about two million
tokens, for the quantum arm and for the controls alike.

What the harness does about it:

- A study **with a conditioning block** sends `qr_population_std:
  73.90027063549903` on every arm that samples through qr-sampler, the
  conditioned arms, the raw arms and the in-engine arms alike
  (`models/envelope.py`, `UNIFORM_BYTE_STD`). The engine's default then
  decides it for no arm, whatever version the engine is. An epsilon arm is
  bent by ε of the standard error this value gives, so its `u` is exactly
  `Φ(z + ε)`.
- A study **without the block** sends no such key and keeps its bytes. Its
  epsilon arm is bent with 73.612 (`LEGACY_BYTE_STD`), as when it was
  registered. Run today, such a study is sampled with the engine's corrected
  default: its `u` values are uniform where the registered ones were not
  quite, and its epsilon arm is bent by 0.996 ε. The archived runs are not
  affected. A new study always has the block.
- The engine writes the `μ` and the standard error it used into every token's
  log row (`ref_mean`, `ref_se`), so `u` can be recomputed from the row, and
  a reader can see which `σ` a run was sampled with.

## The token log is a contract of two programs

The token records of a run (`tier0.jsonl.zst`) are built from files qr-sampler
writes, one per reply. The harness reads them in `tier0/acquire.py` and
qr-sampler writes them in `logging/token_log.py`; the two change in different
repositories. Three rules keep a change on one side from becoming wrong data
on the other:

1. **The log names its layout.** Its first line is a header with
   `log_version`, the sampler's version and the entropy source the engine
   routed the request to. The reader requires a layout it knows
   (`SUPPORTED_LOG_VERSIONS`) and refuses any other, the layout without a
   header included. A refused log taints its one sample (`stateless_row`);
   readiness refuses the engine before a run gets that far.
2. **The log is compared with the request.** The header's entropy source must
   be the `qr_entropy_source_type` the request sent, and every token of the
   reply must have been drawn from `qr_sample_count` bytes. A log that says
   otherwise taints the sample: it was not sampled as the study registers.
3. **A name says what the field holds.** `timestamp_ns` is the wall-clock time
   a token's sampling began (a log of layout 1 held a counter of the machine
   under that name). The entropy source is in the header, once, because it is
   a fact of the request; `is_fallback` on each record says whether that token
   got it. `choice_entropy` is the entropy of the distribution the token was
   drawn from, after truncation.

Two properties of the log itself, both qr-sampler's to keep: a log can hold a
row or two more than the reply has tokens (the engine samples past the token
that ends the reply and discards the result; the reader keeps the reply's),
and a request that the engine preempts or freezes and adds again continues
its file.

## What the operator must set

The operator—not the browser—owns the serving envelope. To claim more than
`sampling_deterministic`, the operator must:

1. Pin the checkpoint hash, tokenizer, qr-sampler, vLLM, Torch/CUDA, numerical libraries,
   GPU model/count, parallel layout, dtype, quantization, and computation-shaping flags.
2. Use the documented serialized replay deployment for `serialized_replay`, including one
   active sequence and prefix caching disabled.
3. Use a compatible full-attention model and verified batch-invariant kernels before
   claiming `load_invariant`.
4. Keep async scheduling, speculative decoding, guided decoding, and unregistered prompt
   templating out of the deterministic lane.
5. Run the verification protocol after every envelope change and retain its report with
   the study artifacts.

The harness checks reported readiness and refuses to silently upgrade the tier. It cannot
change engine-wide settings from a web request, prove an unreported deployment property,
or make an external provider's opaque PRNG deterministic.

## Popup text

**Deterministic means reproducible within a recorded serving envelope—not “temperature
zero,” and not that the model becomes predictable in every environment.**

The seeded PRNG control uses the same draw at each token position when its prompt and seed
are unchanged. On the currently served hybrid-attention model, concurrent load can still
change the forward-pass logits, so today the normal service is
**sampling-deterministic**, not load-invariant. A serialized replay deployment can provide
a stronger tier; full load invariance requires compatible batch-invariant kernels.

The QRNG arm is intentionally fresh. It can only be reproduced by replaying its recorded
entropy stream, and that replay is labelled as a replay—not as a new quantum sample.

The harness records the tier actually achieved in the pre-registration and results. The
operator must pin and verify the model, software, hardware, and engine configuration; this
browser setting cannot change those deployment-wide conditions.

## Replay interpretation

A matching replay supports the integrity of the frozen envelope. A mismatch does not, by
itself, show an effect of quantum entropy: first inspect the tier, cache state, fallback and
taint records, checkpoint and package hashes, engine logs, and whether the same prompt bytes
and derived seed were used. Runs with an entropy fallback or a mismatched envelope must be
reported as such rather than folded into the quantum condition.

For the serving-stack implementation detail and verification runbook, see the qr-sampler
repository's `docs/determinism.md`.
