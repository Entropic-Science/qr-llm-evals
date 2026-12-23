# The next iteration and planned improvements

**This is the one list of work that is still to be done.** Whatever comes out of the smoke, a review or a
pull request is added here, in the table it belongs to. Other documents may hold the detail; this file
links to it. Nothing here is built unless its status says so. `CHANGELOG.md` records what was done and
`docs/DESIGN.md` holds the binding design.

When an item is done, delete its row in the same change and write the changelog entry.

Status of this list: 23 December 2026, before the smoke.

## The next iteration

Do group A first: it needs the smoke's results, and B depends on it. C to E can run beside it.

### A. When the smoke is in

| # | Work | Detail |
|---|---|---|
| A1 | Read the smoke: stops, taint, fallbacks, unread shares, judge rows, verdicts, the decision report. Add every fault found to this list. | [HANDOVER.md](../studies/thesis_prompt_or_physics/HANDOVER.md), section 10 |
| A2 | Calibrate the cost plan with the smoke's measured tokens and speed. | [battery/README.md](../studies/thesis_prompt_or_physics/battery/README.md), "After the smoke test" |
| A3 | Read the new entropy-lane table (`tier0_entropy_lane_integrity`) on real token records. Its thresholds were tested on synthetic data only. | [its README](../evals/tier0_entropy_lane_integrity/README.md) |
| A4 | Collect all changes to readers and token limits and land them as one change, with one raise of `CHECKS_VERSION`. A run is not resumed under another checks version. | [learnings.md](../learnings.md), "Sequencing at the end" |

### B. The full study

| # | Work | Detail |
|---|---|---|
| B1 | Decide the hypotheses, the harness's verdicts, one- or two-sided tests, the size and alpha. Each has a recommended option. | [HYPOTHESES-OPTIONS.md](../studies/thesis_prompt_or_physics/HYPOTHESES-OPTIONS.md) |
| B2 | Decide the evals and sizes, and fill in `study.yaml`. It holds `TO_BE_CONFIRMED`, so the server refuses to launch it. | the study's owner |
| B3 | Build the decision of 14 December 2026: the check of replicate arms is reported beside a verdict and is no longer a gate. A verdict is `invalid` only when less than 90% of the planned data were analysed. | [HYPOTHESES-OPTIONS.md](../studies/thesis_prompt_or_physics/HYPOTHESES-OPTIONS.md), "What the smoke uses" |
| B4 | Measure the memory and time that the analysis and the decision report need at full size. | `analysis/study_module.py` |
| B5 | Make the entropy-lane check use less memory. It took about 850 MB and 6 seconds for 1.7 million tokens on each of two arms (laptop, synthetic records), and both grow with the number of tokens. | `entropy_lane_table` in `tier0/endpoints.py` |
| B6 | Pin the model checkpoint in the study before it is frozen. | [the study's README](../studies/thesis_prompt_or_physics/README.md) |

### C. The harness

| # | Work | Detail |
|---|---|---|
| C1 | Entropy-lane check: count tainted records against the gate instead of dropping them, order the records as they were drawn, and calibrate the thresholds on real records. | [its README](../evals/tier0_entropy_lane_integrity/README.md), "Known limitations" |
| C2 | Evals that no run can produce or that the smoke leaves out: `target_hit_ranking`, `livecodebench` (every reply was cut), `eval_awareness` (gated dataset not on the server), `novelty_bench`. Build what each one needs, or drop it. | `cards/shelved.py`; [battery/README.md](../studies/thesis_prompt_or_physics/battery/README.md), "What the smoke leaves out" |
| C3 | A judge key saved to the account. Work in progress on the branch `saved-judge-key`, with no pull request. Finish it or drop it. | the owner |
| C4 | Supervised sessions accept the host token only, so a signed-in account cannot open a session console. Decide whether that stays. | `api/routes/sessions.py` |
| C5 | Limits of the analysis and the result checks that are stated as not built. Choose which of them the full study needs. | [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), "Limits of designed studies" and "What the checks do not do"; [DESIGN.md](DESIGN.md), "Not built" |
| C6 | The acceptance checks still marked pending. | [ACCEPTANCE.md](ACCEPTANCE.md) |
| C7 | Vite 7 to 8 together with `@vitejs/plugin-react` 5 to 6. The plugin's version 6 needs Vite 8, so pull request #109 cannot be merged alone. | pull request #109 |

### D. The blinded human study (proposal)

`studies/blinded_human_arm/` was merged as a proposal. Nothing is frozen and nobody is recruited.

| # | Work | Detail |
|---|---|---|
| D1 | Fix the session runner before any pilot. It sends the control's seed as `llm_xargs.seed`, and qr-llm-api drops that field: the API takes a top-level `seed` on a control lane. As it stands, the control arm would not be seeded. | `runner/session_runner.py`; qr-llm-api `shaping.py` |
| D2 | Fix how the runner learns the entropy source. It reads a header `X-QR-SOURCE`, which qr-llm-api does not send, so every session would fail its audit. The API sends `X-QR-Entropy-Source`, which names the source of the lane and not what each token drew. Decide what evidence a session needs, then test against the real API; the self-test uses a stub. | `runner/session_runner.py`; qr-llm-api `app.py`; [CHAT_SURFACE.md](../studies/blinded_human_arm/CHAT_SURFACE.md) |
| D3 | Decide the chat surface, review the consent text, and freeze the pre-registration. | [its README](../studies/blinded_human_arm/README.md) |

### E. The engine and the box

| # | Improvement | Status | Depends on |
|---|---|---|---|
| 1 | [Make the sampler faster](#1-make-the-sampler-faster) | proposed, recommended first | nothing |
| 2 | [Run more streams on the current model](#2-run-more-streams-on-the-current-model) | proposed, a short test | a window with no runs |
| 3 | [Add memory to the box](#3-add-memory-to-the-box) | proposed | a hardware purchase |
| 4 | [Upgrade the engine to Qwen4-35B-A3B](#4-upgrade-the-engine-to-qwen4-35b-a3b) | proposed, wait for vLLM | 3, and a stable vLLM that supports it |
| 5 | Confirm that the box runs the qr-llm-api version that caps a person's context at 65,536 tokens, so that a long chat does not push research out of the engine | built in qr-llm-api, not checked on the box | nothing |

The rest of this file is the detail of group E.

## Engine throughput and the Qwen4 upgrade

Investigated on 16 December 2026. No setting of the box was changed.

### Summary

- The engine generates about 140 tokens per second with 12 streams.
- Qwen4-35B-A3B would give an estimated 150 to 220 at 12 streams, and 235 to
  360 at 32 to 64 streams.
- The published 2,000 to 4,000 tokens per second are out of reach for now. Our
  sampler costs about 1.6 ms per token whatever the model is, which caps the
  engine near 600 tokens per second.
- A sampler four times faster would help the current model at once and is what
  makes Qwen4 worth the work: an estimated 340 to 660 at 32 to 64 streams.
- The upgrade is moderate to hard. The edits in our repositories are small.
  The risk is in vLLM: a version that was not released when this was written,
  and a four-card split that nobody has reported working.

### The engine today

| Item | Value |
|---|---|
| GPUs | 4 × RTX 5060 Ti 16 GB, PCIe 4.0 ×4 each, no NVLink |
| Split | pipeline parallel over 4 cards, 16 layers each |
| Model | Qwen3.8-27B PrismaAQUA 5.5 bit, 64 layers, vocabulary 248,320 |
| Software | vLLM 0.24.0, torch 2.11.0+cu130, transformers 5.13.0 |
| Streams | `SHARED_MAX_NUM_SEQS=16`, of which a run uses 12 |
| KV cache | 246,813 tokens in all; 15 to 35% used at 12 streams |
| CPU and memory | Ryzen 5 9600X (6 cores, 12 threads); one 32 GB DDR5 module, about 17 GB available |
| Board | ASUS TUF Gaming B650E-Plus WiFi, three memory slots free |

### Where the time goes

**Measured.** Median generation throughput from three weeks of the engine's
log, leaving out intervals with much prompt processing:

| Streams | Tokens/s | Time per step |
|---|---|---|
| 2 | 31 | 64 ms |
| 4 | 60 | 67 ms |
| 8 | 107 | 75 ms |
| 12 | 140 | 86 ms |
| 16 | 163 (9 intervals only) | 98 ms |

A step gives every running stream one token. Over a 30 second sample the
engine made 332 steps of about 12 tokens, so all streams travel through the
four cards as one batch. While one card works the others mostly wait: they
drew 40 to 52 W of 180 W, although `nvidia-smi` shows up to 100%.

**The split between model and sampler.** qr-sampler writes its stage times to
`/tmp/qr_sampler_perf_status.json`. Its `to_numpy` stage includes the wait for
the GPUs and is divided by the number of rows, so multiplied back it is about
the model's time:

| | 1 stream | 12 streams |
|---|---|---|
| Model (`to_numpy` × rows) | 50 ms | 62 ms |
| Sampler (the rest of the step) | 6 ms | about 24 ms |

This gives two straight lines for N streams, each from two points:

- model: 49 + 1.1 N ms
- sampler: 4.5 + 1.6 N ms

Together they predict 75 ms at 8 streams and 97 ms at 16. The log shows 75
and 98.

**Inside the sampler.** Average per token at 12 streams: token selection
8.7 ms, waiting for entropy 5.5 ms (95th percentile 12.4 ms), temperature
2.6 ms. The rows overlap in threads, so these do not add up to the step time.
With one stream, selection takes 4.8 ms and temperature 0.25 ms, so the
threads slow each other down.

### Estimates

Total tokens per second. Only the first column's values at 12 and 16 streams
are measured.

| Streams | Current model | Current model, sampler 4× faster | Qwen4 | Qwen4, sampler 4× faster |
|---|---|---|---|---|
| 12 | 140 (measured) | 175 | 150–220 | 195–335 |
| 16 | 163 (measured) | 215 | 180–240 | 235–370 |
| 24 | 200 | 280 | 210–280 | 295–450 |
| 32 | 230, KV cache tight | 325, KV cache tight | 235–300 | 340–500 |
| 64 | does not fit well | does not fit well | 290–360 | 450–660 |

How the Qwen4 columns were made:

1. The shape over concurrency comes from an RTX 6000 Ada without speculative
   decoding: 449 tokens/s at 4 streams, 689 at 8, 1,094 at 16, 1,564 at 32 and
   2,114 at 64 ([qwen4-fast](https://github.com/extra2byte/qwen4-fast)). The
   values from 16 up use a different output head from those at 4 and 8.
2. Each step time is scaled to one RTX 5060 Ti: by memory bandwidth (about
   2.1×) for the fast end and by compute (about 3.6×) for the slow end, plus a
   few milliseconds for the hops between cards.
3. Check against our own card type: two RTX 5060 Ti in tensor parallel give 94
   tokens/s at 1 stream and 208 at 4
   ([source](https://dev.to/gjstoychev/parallel-agents-on-qwen4-four-coding-agents-on-two-rtx-5060-ti-5o5)).
   That is 19 ms per step at 4 streams, the fast end of the range.
4. The sampler's time is added unchanged, because both models have a
   vocabulary of 248,320.

What could make these wrong: no report uses four of these cards or PCIe ×4,
the sampler line is extrapolated beyond 16 streams, prompt processing is left
out, and the entropy server is assumed to keep up.

### Published results

All are for Qwen4-35B-A3B, on other hardware and with other settings.

| Hardware | Speculative decoding | Streams | Tokens/s | Source |
|---|---|---|---|---|
| 2 × RTX 5060 Ti, vLLM, NVFP4 | off | 1 / 4 | 94 / 208 | [dev.to](https://dev.to/gjstoychev/parallel-agents-on-qwen4-four-coding-agents-on-two-rtx-5060-ti-5o5) |
| 2 × RTX 5060 Ti, llama.cpp, Q4 | off | 1 | 91–109 | [gshell.dev](https://gshell.dev/blog/qwen4-35b-rtx-5060-ti/) |
| 2 × RTX 5060 Ti, capy-flash | on | 1 / 8 | 147 / 271 | [club-5060ti](https://github.com/5p00kyy/club-5060ti/blob/main/docs/capy-qwen4-35b-a3b.md) |
| RTX 5090, vLLM, NVFP4 | off | 22 / 40 | 2,198 / 3,189 | [vLLM forum](https://discuss.vllm.ai/t/qwen4-35b-nvfp4-rtx5090-3000tk-seg-1m-context/3281) |
| H100 NVL, vLLM, FP8, 1K in / 256 out | off | 1 / 64 | 222 / 3,049 | [arXiv 2612.17856](https://arxiv.org/abs/2612.17856v1) |

## 1. Make the sampler faster

The work is in the [qr-sampler](https://github.com/Entropic-Science/qr-sampler)
repository. It helps both models and needs no new hardware.

A benchmark of `TokenSelector.select` on a laptop, with made-up logits at
248,320 tokens, shows which settings are slow. The box is faster in absolute
terms; compare the rows with each other.

| Setting | One token | 12 tokens, best thread count |
|---|---|---|
| No cut | 9.5 ms | 37 ms |
| `top_p` 0.95 without `top_k` | 52 ms | 234 ms |
| `top_k` 20 with `top_p` 0.95 | 2.4 ms | 15 ms |

Without a cut, the main costs were the logarithm over the whole vocabulary for
the logged choice entropy (6.1 ms), the softmax (2.6 ms) and finding the top
512 candidates (2.4 ms). With `top_p` alone it was the full sort (31 ms).

Recommended, in this order:

1. **Choice entropy without the full logarithm.** Use
   `H = ln Z - dot(exp(s), s) / Z`, as `temperature/base.py` already does. The
   logged value may change in its last digits; the chosen token does not.
2. **`top_p` without a full sort.** Find the nucleus inside a partial top set
   and fall back to the full sort when the set does not hold enough mass.
3. **Fewer threads.** The default is one per CPU thread, 12 on this box, while
   vLLM keeps two to three cores busy. Six threads were slightly faster than
   12 in most laptop cases. Test `QR_APPLY_PARALLEL_ROWS` at 4, 6 and 8.
4. **Softmax, temperature and the top candidates on the GPU.** Send only the
   candidates to the CPU and fetch the full row only when the draw falls
   outside them. This has the largest potential and needs the most care.
5. **Look at the entropy path.** Run Qbert0G's `scripts/throughput_check.py`
   at 12, 24 and 32 streams. It says whether the cards limit the engine and
   which draw sizes pass.

Rules for this work:

- The selected token must be the same for the same logits and the same draw.
  Items 2 and 4 must prove it with qr-sampler's equivalence tests. Arithmetic
  on the GPU can round differently, so any difference must be decided on
  openly and never introduced in the middle of a study.
- One entropy draw per token, made after the logits exist, stays as it is.
- Adding `top_k` to a study to gain speed changes the distribution that is
  sampled. That is a decision about the study, not an optimisation.

Done when the sampler takes about 6 ms or less per step at 12 streams, from
about 24 ms now.

**Later idea: several batches in the pipeline.** The cards mostly wait because
all streams form one batch. Splitting the streams into four groups would keep
more cards busy. With today's sampler it gains almost nothing, because the
sampler blocks the last card: about the same at 12 streams and 250 instead of
230 at 32. After a 4× faster sampler it could give about 425 instead of 325 at
32. It needs a change to vLLM's scheduling.

## 2. Run more streams on the current model

Expected: about 200 tokens per second at 24 streams, from 140 at 12.

1. Choose a window with no runs. The engine must be restarted.
2. Set `SHARED_MAX_NUM_SEQS=28` in `/etc/qr-server/qr-server.env` and
   `QR_EVALS_MAX_INFLIGHT=24` in the harness's environment file. This keeps
   four slots for people.
3. Run a short study and watch the KV cache, the preemptions, the entropy wait
   and the fallback count.
4. Go back to 16 and 12 if preemptions appear, the KV cache stays above about
   80%, or tokens fall back.

Limits to keep in mind:

- The cache holds about 8,800 tokens per stream with 28 streams. Evals with
  long reasoning need more.
- Each reply gets slower, from about 12 to about 8 tokens per second. Chat
  users on the same engine will notice.
- Half of the streams are quantum replies, so the two cards serve 12 at once
  instead of 6.
- Do not change the number of streams during a study. Batch composition
  changes the logits slightly (`docs/determinism.md`).

## 3. Add memory to the box

- vLLM keeps Qwen4's n-gram table in pinned host memory: 20.5 GB in FP8. The
  box has about 17 GB available of 30, so the default setup does not fit.
- Add one 32 GB DDR5 module that matches the present one, in the other
  channel (channel A). That gives 64 GB in dual channel. Filling all four
  slots often forces lower memory speeds.
- The box now runs on a single memory channel. A second one doubles the memory
  bandwidth and may also speed up the sampler, which reads large arrays in
  several threads. This is untested.
- The alternative is to read the table from disk:
  `--engram-config '{"disk_offload": true}'`, reported to cost 1 to 5% of
  decode speed. It was reported for the first Qwen4 build of vLLM; check that
  the released version has it.

## 4. Upgrade the engine to Qwen4-35B-A3B

### The model

- Open weights since 3 or 4 December 2026 (sources differ), Apache 2.0
  ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- 35B parameters with about 3B active per token, plus a 20B n-gram table and a
  2B head for speculative decoding.
- 40 layers: 30 with linear attention and 10 with sparse attention. Only those
  10 keep a KV cache, about 25 KiB per token at 16 bits. Four cards should hold
  roughly a million tokens, against 247,000 today.
- 4-bit (NVFP4) checkpoints are about 47 GB. The ones we found are community
  uploads, for example
  [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4).
- Alibaba reports 61.8 on DeepSWE against 42.2 for Qwen3.8-27B
  ([source](https://thenewstack.io/alibaba-qwen4-open-weights/)). We found no
  independent comparison on the same version of a general index.

### What makes it hard

| Area | Difficulty | Why |
|---|---|---|
| vLLM version | high | We run 0.24.0. The [recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) asks for 0.36.0 or later; the latest stable release was 0.35.0. |
| Split over four cards | high, unproven | See below. |
| qr-sampler on the new vLLM | medium | The logits processor, the health middleware and the engine metrics we read may have changed over a dozen releases. |
| Host memory | easy with a purchase | See improvement 3. |
| Checkpoint | medium | Community quantisation, so it needs its own quality check. One card warns of a vLLM path where a missing scale tensor can zero every expert. |
| Presets, limits and studies | medium, mostly running time | Tuned and measured on the current model. |
| Code in our repositories | low | Names, parser and layer split. |

**The split.** Pipeline parallel suits this box, but the only report for this
model ran out of memory on two RTX 5060 Ti
([vLLM #72074](https://github.com/vllm-project/vllm/issues/72074)). A merged
fix ([#60234](https://github.com/vllm-project/vllm/pull/60234)) allows it for
the related Qwen3.8-Flash-Next and does not mention Qwen4-35B-A3B. Tensor
parallel works for some people on two cards and crashes for others. It also
pins one copy of the n-gram table per card, so four copies would not fit even
in 64 GB without reading the table from disk.

**Speculative decoding stays off.** vLLM refuses to start with both
speculative decoding and a custom logits processor, and it would break our
rule of one draw per token. Ignore published speeds that use "MTP".

### What has to change

- **Engine unit** (`qr-sampler/deployments/qr-server/` and the drop-in on the
  box): model path; `VLLM_PP_LAYER_PARTITION` for 40 layers in multiples of 4,
  for example `8,12,12,8`; `--tool-call-parser qwen4`; no `--speculative-*`
  flag.
- **Reasoning parser:** today's engine runs without one. Leave it off unless
  the harness's readers are tested with it, because it moves the thinking text
  to another field of the reply.
- **qr-sampler:** run the engine tests against the new vLLM, above all
  `test_vllm_lp_abi.py` and `test_vllm_health.py`.
- **This repository:** `checkpoint`, `description` and `tps` in
  `config/models.yaml`; the vLLM metric names in `client/metrics.py`; the stub
  engine if replies change shape. The thinking switch we send
  (`enable_thinking`) is still supported by the model card.
- **qr-llm-api:** `QR_API_HF_ID`, the model names in `lanes.py`, and the API,
  OpenRouter and privacy documents.
- **qr-llm-owui and qr-llm-qthought:** display names, and the tool-call parser
  in qthought's `vllm_registry.py`.
- **Presets:** retune the creative and qthought presets.
- **Evals:** read the canary's replies again and set the token limits from
  them. Thinking length will differ.

### Effect on studies

- Never change the model during a study. Results from the two models cannot
  be pooled or compared as one.
- The served name `qr-llm` would stay the same, so it does not tell the models
  apart. Make sure every run records the checkpoint before the switch.
- Pilot results on the current model do not carry over to a Qwen4 study.
- A possible gain: vLLM reports bit-identical results whatever the batch for
  Qwen4 (`VLLM_BATCH_INVARIANT=1`), at 7 to 21% lower speed on a GB200
  ([vLLM blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)). The current
  model cannot do this. If it works on our cards, seeded replies could be
  replayed exactly under load. Whether it works with a pipeline split is
  unknown.

### Plan

1. **Wait** for a stable vLLM release that names Qwen4-35B-A3B, and install
   the memory.
2. **Prepare** a separate environment beside `/opt/vllm-venv`, and download
   the checkpoint. Both can be done while the current engine runs.
3. **Test loading** in a window with no runs: current engine stopped, four
   cards, qr-sampler active, speculative decoding off.
4. **Go or no-go.** Continue only if all of these hold:
   - it loads on four cards and stays up under load;
   - every token shows one draw and no fallback;
   - it reaches at least 200 tokens per second at 16 streams, or at least 1.3
     times the current model at the same number of streams;
   - the KV cache holds the intended number of streams.
5. **Check quality** with a few scored evals against the current model, to
   catch a broken quantisation.
6. **Switch** the unit, names and presets together, then run the full canary.
7. **Keep the way back:** leave the old environment, checkpoint and unit file
   in place until the first study on Qwen4 is complete.

## Related corrections

- `config/models.yaml` assumes 400 tokens per second for `qr-llm`. The
  measured value is about 140, so time estimates are about three times too
  short. Check what prints this value before changing it: the generated
  `docs/evals.md` and the pre-registrations do.

## Open questions

- Does a four-card pipeline split work for Qwen4-35B-A3B?
- Which vLLM release supports it, and does qr-sampler pass its tests there?
- How many draws per second can the two quantum cards serve at 24 and 32
  streams?
- How much does a second memory module speed up the sampler?
- Would two cards for Qwen4 be enough, leaving two for something else? Tensor
  parallel on two cards is the setup with the most reports.
