# tier0_entropy_lane_integrity — T0-e Entropy-lane integrity battery

Zero generation. Runs on `derived:tier0_log` (needs `engine_log`: the consumed
uniform `u` is an engine-log field). The question this card answers before any
arm contrast: **are the entropy lanes themselves trustworthy?** A dead source,
a replaying buffer, or two nominally independent lanes fed by one stream turns
every QRNG-vs-PRNG comparison into an artifact, and the existing Tier-0
endpoints — which all look at the *model's* stream — would not notice.

## Lanes and battery

Records are grouped into lanes by `entropy_device` within an arm. A lane with
fewer than 256 uniforms (`MIN_SAMPLES_PER_LANE`) reports `insufficient` and
skips the autocorrelation, spectral and collapse checks; the replay checks
(E4) still run from 4-uniform windows (`LANE_RUN`) up, so an exact replay can
be caught before the spectral battery has enough data.

| Lane | What it computes | Null / threshold |
| --- | --- | --- |
| E1 | FFT autocorrelation z battery on each lane's uniform series, all lags to `max_lag` (default 512) | white null, SD 1/sqrt(n); two-sided Bonferroni over every lane x lag the run tests, alpha 0.05 |
| E2 | Periodogram spectral flatness of each lane's uniforms (unpadded rFFT, all non-DC positive bins) | white-theory constant exp(-gamma) = 0.5615; flag outside +/- 0.10 (fixed screening tolerance — false-positive rate grows for short lanes; not a finite-sample exact test) |
| E3 | Spread of the draw's byte mean (`sample_mean`, raw reads) | flag when the per-draw byte-mean SD falls below half the standard error the amplifier's own draw size implies (`UNIFORM_BYTE_STD / sqrt(conditioning.draw_bytes)`; default 25,600 bytes/draw -> cutoff ~0.231) |
| E4 | Shared fate: `LANE_RUN` consecutive identical uniforms inside one lane (replaying buffer) or across two differently named devices (one stream feeding both) | `u = Phi(byte_mean)` is discrete: *single* cross-lane matches are expected by collision and are never flagged; a 4-window match has expectation ~1e-12 per lane pair under the default draw (near-continuous `u`) |

E1 extends `qr_llm_evals.tier0.endpoints.lag1_autocorr` (descriptive, lag 1
only) to the whole lag axis; E4 is the offline, per-token analogue of the
Qbert0G `CoherenceMonitor`. Same-named devices across arms are exempt from the
cross-lane check: an identical seeded stream there is the frozen study's
common-random-numbers design, not an audit fault.

## Endpoints

- `entropy_lane_pass` (primary): three-state — `1` when every qualifying lane
  is flag-free, `0` when any lane flag or cross-lane shared run exists, and
  `None` (**unassessed**) when the run has no lane with enough uniforms to
  audit. Zero evidence never certifies integrity. Contrasts compare the pass
  values per side; every arm of a contrast side must contribute a qualifying
  lane or the contrast is reported unavailable.
- `entropy_lane_max_abs_z`, `entropy_lane_sf_gap` (secondary): the worst
  observed values behind the gate. The table also carries per-lane rows, a
  `verdict`/`coverage` summary, the Bonferroni threshold actually used, and
  the duplicate lane pairs.

This is an engineering screening gate with per-component thresholds, not a
globally family-wise-calibrated test, and it audits structure only: an
independent but non-uniform stream can pass every lane check. An integrity
`pass` is not a certificate that the numbers come from a genuine hardware
entropy source.

## Why this exists (worked example, real hardware)

A CipherStone QBERT-family QRNG in an external archive (separate from the
Crypta hardware this harness draws from, same class of device) was caught dead
two independent ways: all-pairs Gram correlation across streams (z = 15.4
after multiplicity control) and within-stream serial structure (lag-1 z = 6.9,
spectral flatness 0.49 against the 0.5615 white value). Byte-mean statistics
alone served it happily. Every statistic in this card was chosen because it
would have caught that source from the token log alone.

## Known limitations (follow-ups)

- The analysis loader drops tainted token records before this audit sees them;
  an integrity gate should count entropy-fallback/taint exclusions against the
  gate rather than audit only the surviving clean subset.
- Archived record order is not guaranteed to equal physical stream order;
  order-sensitive checks (E1/E2/E4) currently span request boundaries.
- Component thresholds (E2 tolerance, E4 window length) are screening choices;
  Monte-Carlo calibration against the real amplifier and archive protocol is
  future work.

## Status

`implemented`, `selectable: false` — the battery ships wired into the analysis
layer (`analysis/endpoints.py` builds it from archived engine-log token
records for every planned entropy-lane endpoint).
