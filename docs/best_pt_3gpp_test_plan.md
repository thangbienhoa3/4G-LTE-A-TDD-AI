# `best.pt` independent 3GPP/MathWorks test plan

## Scope

`best.pt` is a channel estimator with a fixed tensor contract, not a complete
LTE equalizer. It accepts `[N,7,1200,2]` and estimates a complex
`[N,2,1200,14]` channel. The test suite therefore measures channel MSE and
NMSE. It does not claim BER, BLER, throughput, or formal 3GPP conformance.

The supported contract is LTE uplink SISO, 100 RB (20 MHz), normal cyclic
prefix, 14 SC-FDMA symbols, full-band contiguous PUSCH, TDD configuration 0.
MIMO, other bandwidths, extended CP, and partial allocation require a changed
input contract and retraining; silently reshaping them would not be a valid
test.

## Independence controls

- The suite never reads the train, validation, or saved test HDF5 shards.
- It generates every waveform online with seeds beginning at `100001`; the
  known generator namespace is `1:1000`.
- Every realization receives a unique seed and the executed seed range is
  saved in the MAT report.
- The channel uses the documented MathWorks GMEDS model with 32 oscillators;
  training generation used 16. This reduces dependence on one oscillator
  discretization.
- This is independent test data, but not a fully independent implementation:
  both generation paths use LTE Toolbox. A second validated channel engine is
  still required before making a strong simulator-generalization claim.

## Test matrix

The six canonical propagation environments are:

| Environment | Delay profile | Maximum Doppler |
|---|---:|---:|
| AWGN/static | Fading off | 0 Hz |
| EPA5 | EPA | 5 Hz |
| EVA5 | EVA | 5 Hz |
| EVA70 | EVA | 70 Hz |
| ETU70 | ETU | 70 Hz |
| ETU300 | ETU | 300 Hz |

For every environment, the standard preset executes:

| Category | SNR (dB) | SRS age (ms) | Purpose |
|---|---|---|---|
| Canonical | `-5:5:30` | `1,2,5,10` | Full training-domain boundary/grid coverage |
| Interpolation | `-2.5:5:27.5` | `2,5` | Previously unseen SNR half-steps |
| Extreme SNR | `-15,-10,35,40` | `1,10` | Extrapolation and high-SNR error floor |
| Stale SRS | `-5,10,30` | `20,50` | Context age beyond the training maximum |
| Extreme mobility | `-5,10,30` | `1,10` | EPA500, EVA500, and ETU1000 non-canonical stress cases |

The first two categories use 3GPP/MathWorks channel definitions. The latter
three are explicitly labeled engineering stress tests and are not described as
3GPP conformance cases.

The presets use 1, 10, or 100 independent trials per point:

```matlab
% Plumbing check only; not statistically sufficient
run_best_pt_3gpp_test_suite("artifacts/models/best_pt_matlab.mat",Preset="smoke")

% Routine regression suite
run_best_pt_3gpp_test_suite("artifacts/models/best_pt_matlab.mat",Preset="standard")

% Publication-quality Monte Carlo suite
run_best_pt_3gpp_test_suite("artifacts/models/best_pt_matlab.mat", ...
    Preset="full",OutputDir="best_pt_3gpp_full")
```

## Metrics and diagnostics

For each independent realization:

```text
MSE  = mean(|H_est - H_true|^2)
NMSE = MSE / max(mean(|H_true|^2), 2e-8)
```

The report preserves raw per-realization values and summarizes the mean MSE,
mean/median/p95 NMSE, mean NMSE in dB, and a 95% confidence interval over
independent realizations. It compares `best.pt` with:

1. clamped linear interpolation of raw DM-RS LS;
2. default `lteULChannelEstimate`;
3. 1x1/linear `lteULChannelEstimate`.

A diagnostic flag is raised when neural mean NMSE is more than 0.5 dB worse
than the best baseline at the identical condition. This is a project
regression rule, not a threshold from 3GPP.

Each canonical environment gets an MSE/NMSE-vs-SNR figure. A seventh overview
shows neural NMSE for each environment and SRS age. The MAT file contains the
full manifest, source list, raw samples, summaries, and diagnostic table; CSV
copies make the manifest and results easy to audit.

## Verified smoke result

The complete smoke preset ran successfully over 35 fresh realizations and
produced all seven figures. It identified five failures, all at the `40 dB`
high-SNR extrapolation point (AWGN, EPA5, EVA5, EVA70, and ETU70). This is
consistent with a learned residual/error floor: the non-neural LS baseline
continues to improve as noise vanishes, while the network retains a correction
bias. The smoke preset has only one realization at most conditions, so these
are leads to confirm with the standard or full preset, not final statistics.

## Authoritative sources

- [3GPP TS 36.104 — E-UTRA Base Station radio transmission and reception](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=2412)
- [3GPP TS 36.141 — E-UTRA Base Station conformance testing](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=2421)
- [3GPP TS 36.211 — Physical channels and modulation](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=2425)
- [MathWorks: LTE propagation channel models](https://www.mathworks.com/help/lte/ug/propagation-channel-models.html)
- [MathWorks: `lteFadingChannel`](https://www.mathworks.com/help/lte/ref/ltefadingchannel.html)
- [MathWorks: `lteULChannelEstimate`](https://www.mathworks.com/help/lte/ref/lteulchannelestimate.html)
- [MathWorks: `lteULPerfectChannelEstimate`](https://www.mathworks.com/help/lte/ref/lteulperfectchannelestimate.html)
- [MathWorks: PUSCH throughput conformance test](https://www.mathworks.com/help/lte/ug/pusch-throughput-conformance-test.html)

MathWorks documents EPA, EVA, and ETU as low-, medium-, and high-delay-spread
profiles and lists EPA5, EVA5, EVA70, ETU70, and ETU300 as the associated LTE
propagation conditions. It also documents that `lteFadingChannel` implements
the TS 36.101/36.104 multipath fading model and that
`lteULPerfectChannelEstimate` provides the synchronized ground-truth channel
for that model.
