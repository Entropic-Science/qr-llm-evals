# tier0_entropy_lane_integrity — T0-e Entropy-lane integrity battery

Zero generation. Runs on `derived:tier0_log` (needs `engine_log`: the consumed
uniform `u` is an engine-log field). The question this card answers before any
arm contrast: **are the entropy lanes themselves trustworthy?** A dead source,
a replaying buffer, or two nominally independent lanes fed by one stream turns
every QRNG-vs-PRNG comparison into an artifact, and the existing Tier-0
endpoints — which all look at the *model's* stream — would not notice.

## Lanes and battery

Records are grouped into lanes by `entropy_device` within an arm; lanes with
fewer than 256 uniforms are reported `insufficient` and never flagged.

| Lane | What it computes | Null / threshold |
| --- | --- | --- |
| E1 | FFT autocorrelation z battery on each lane's uniform series, all lags to `max_lag` (default 512) | white null, SD 1/sqrt(n); Bonferroni over lanes x lags at alpha 0.05 |
| E2 | Periodogram spectral flatness of each lane's uniforms | white-theory constant exp(-gamma) = 0.5615; flag outside +/- 0.10 |
| E3 | Spread of the draw's byte mean (`sample_mean`, raw reads) | flag when the per-draw byte-mean SD collapses below 1.0 |
| E4 | Exact duplicate uniforms across different lanes | the uniforms are 64-bit draws in [0, 1): a cross-lane duplicate has probability ~0 unless one stream feeds both lanes |

E1 extends `qr_llm_evals.tier0.endpoints.lag1_autocorr` (descriptive, lag 1
only) to the whole lag axis; E4 is the offline, per-token analogue of the
Qbert0G `CoherenceMonitor`.

## Endpoints

- `entropy_lane_pass` (primary): 1 when no lane flags and no cross-lane
  duplicate exists; 0 when any does. A 0 means the run's entropy contrast is
  confounded — it is not evidence about the model.
- `entropy_lane_max_abs_z`, `entropy_lane_sf_gap` (secondary): the worst
  observed values behind the gate. The table also carries per-lane rows, the
  Bonferroni threshold actually used, and the duplicate lane pairs.

## Why this exists (worked example, real hardware)

A CipherStone QBERT-family QRNG in an external archive (separate from the
Crypta hardware this harness draws from, same class of device) was caught dead
two independent ways: all-pairs Gram correlation across streams (z = 15.4
after multiplicity control) and within-stream serial structure (lag-1 z = 6.9,
spectral flatness 0.49 against the 0.5615 white value). Byte-mean statistics
alone served it happily. Every statistic in this card was chosen because it
would have caught that source from the token log alone.

## Status

`planned`, `selectable: false` — the battery code ships with this PR; flip to
`implemented` once it lands, per the registry convention in
`docs/add-an-eval.md`.
