# Light LTE RB benchmark for the main optional-SRS student runner

Run: 22/10/2026. Reproduce: `.venv/Scripts/python.exe src/benchmarks/benchmark_optional_student_rb_light.py`.

Historical screen before the retained executor was selected. The K=300 numbers
below describe the preceding residual fusion route; rerunning now uses the
available deployment bundle. See [retained executor decision](student_fast_cpu.md).
Further optimization remains paused.

LTE grids: 12 subcarriers/RB at 15 kHz SCS (TS 36.211 section 5.2.3);
5/10/15/20 MHz map to 25/50/75/100 RB (TS 36.101 table 5.6-1).
These are full-grid widths; this does not validate every UE band or SRS/PUSCH scheduling configuration.

B=Rx=1, FP32 CPU, ORT ALL, sequential, intra/inter=1, spinning off.
Three short rounds, two seeded synthetic receiver inputs/mode, 48 timed calls/config/mode.
Three warmups/input/config/round; 0.1 s rests between rounds, 0.2 s between modes, 0.3 s between RB cases.
No padding/tiling or fake waveform targets. Only ORT calls timed; preparation, restoration, copies, setup and parity excluded.

| MHz | RB | K | Route | With SRS p50/p95 us | No SRS p50/p95 us | p50 speedup vs dynamic run with/no SRS |
|---:|---:|---:|---|---:|---:|---:|
| 5 | 25 | 300 | static_avx2_bound | 345.00/379.68 | 373.00/537.68 | 1.183x/1.184x |
| 10 | 50 | 600 | dynamic_bound | 652.25/725.15 | 597.90/646.43 | 1.002x/1.026x |
| 15 | 75 | 900 | dynamic_bound | 859.95/1316.20 | 829.60/900.88 | 1.037x/1.015x |
| 20 | 100 | 1200 | dynamic_bound | 1089.45/1310.58 | 1065.60/1204.05 | 0.993x/1.016x |

Output matches the original dynamic session exactly in FP32 for both modes at all four widths.
K=300 uses the integrated static+AVX2 route. Other widths use dynamic+binding; this run does not extend static/fusion coverage.
Synthetic observations measure latency/shape/parity only: no NMSE or multiband waveform accuracy claim.
48 calls are a short screen; p95 and small mode differences are uncertain. No sustained throughput or thermal claim.
Raw timings, per-round medians, hashes and environment: `artifacts/results/optional_student_rb_light.json`.

Sources: [TS 36.101](https://etsi.org/deliver/etsi_ts/136100_136199/136101/08.10.00_60/ts_136101v081000p.pdf),
[TS 36.211](https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/19.01.00_60/ts_136211v190100p.pdf).
