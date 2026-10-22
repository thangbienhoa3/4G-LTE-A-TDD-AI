# Two-thread spinning screen

20 October 2026, ORT 1.30.0. Reproduce:

```powershell
.venv/Scripts/python.exe src/benchmarks/try_two_thread_spinning.py --run-id run1
.venv/Scripts/python.exe src/benchmarks/try_two_thread_spinning.py --run-id run2
```

Retained depthwise AVX2 model, NumPy reusable packing/restoration and CPU I/O
binding; no experimental tail fusion. ORT ALL, sequential graph, inter-op=1.
Only intra-op threads/spinning change. Each process runs nine rotating-order
rounds, 32 real 25-RB rows per SRS mode, ten warmups per block. Session setup
is excluded; each configuration's session is destroyed before the next is
created to avoid idle spinning pools competing with the measured session.

| Run | Mode | Config | p50 us | p95 us |
|---|---|---|---:|---:|
| 1 | SRS | 1 thread off | 1191.50 | 1242.27 |
| 1 | SRS | 2 threads off | 1179.55 | 1359.53 |
| 1 | SRS | 2 threads on | 1102.50 | 1263.74 |
| 1 | No SRS | 1 thread off | 1191.75 | 1263.97 |
| 1 | No SRS | 2 threads off | 1182.70 | 1359.26 |
| 1 | No SRS | 2 threads on | 1101.05 | 1269.74 |
| 2 | SRS | 1 thread off | 1179.30 | 1254.39 |
| 2 | SRS | 2 threads off | 1187.00 | 1357.34 |
| 2 | SRS | 2 threads on | 1098.65 | 1252.21 |
| 2 | No SRS | 1 thread off | 1189.15 | 1254.16 |
| 2 | No SRS | 2 threads off | 1170.90 | 1402.11 |
| 2 | No SRS | 2 threads on | 1091.90 | 1263.21 |

Spinning on reduced p50 by 6.84–8.18% against one thread and won all nine
rounds in each mode in both runs. Against two threads off, the p50 reduction
was 6.49–7.44%. Output drift was zero on all 32 rows in both modes/configs.
Spinning off did not show a consistent meaningful p50 gain and worsened p95.
Spinning on p95 ranged from 0.17% better to 1.73% worse than one thread.
Retain deployment defaults pending evaluation of acceptable tail latency and
CPU budget. The script records approximate process CPU/wall ratios; these
short Windows blocks have noisy CPU-time accounting and do not establish
precise utilization or power savings/cost.

This is a warm first-shard screen, not a full/blind validation or a workload
with realistic arrival gaps. Disk, receiver estimation and decoding excluded.
Raw evidence is in `artifacts/results/two_thread_spinning/run1.json` and
`run2.json`. Compilation and git whitespace checks also passed.

## Four threads with spinning enabled

Historical runs used the same protocol to compare one thread off, two threads
on, and four threads on. The four-thread option was removed after this screen;
the script now retains only the one/two-thread off/on comparison.

| Run | Mode | Config | p50 us | p95 us |
|---|---|---|---:|---:|
| 1 | SRS | 1 thread off | 1194.95 | 1249.44 |
| 1 | SRS | 2 threads on | 1101.85 | 1255.91 |
| 1 | SRS | 4 threads on | 1113.30 | 1378.07 |
| 1 | No SRS | 1 thread off | 1189.90 | 1262.75 |
| 1 | No SRS | 2 threads on | 1102.85 | 1337.21 |
| 1 | No SRS | 4 threads on | 1123.65 | 1479.30 |
| 2 | SRS | 1 thread off | 1171.25 | 1315.67 |
| 2 | SRS | 2 threads on | 1095.85 | 1278.16 |
| 2 | SRS | 4 threads on | 1121.00 | 1322.28 |
| 2 | No SRS | 1 thread off | 1171.85 | 1316.02 |
| 2 | No SRS | 2 threads on | 1084.15 | 1266.31 |
| 2 | No SRS | 4 threads on | 1117.00 | 1377.14 |

Four threads on was slower than two threads on in p50 (1.0–3.0%) and p95
in both modes across both runs. All physical output drift checks were zero.
There is no evidence to choose four threads over two for this workload.
Raw reports: `four1.json`, `four2.json` in the same artifact directory.
