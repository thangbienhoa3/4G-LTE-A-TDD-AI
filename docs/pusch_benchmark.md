# Đánh giá prompt và framework LTE TDD PUSCH

## Benchmark RB gọn — phiên bản đang có trong workspace

Entry point: `matlab/benchmark_pusch_rb.m`. Chỉ một file MATLAB, dùng lại
`src/deployment/pusch_onnx_runtime.py` và `src/deployment/plot_pusch_results.py`.
Các hàm `config_lte_tdd_pusch` / `run_pusch_benchmark` trong phần mô tả lịch sử
bên dưới hiện không có trong workspace; dùng entry point này để triển khai.

### Build / chuẩn bị

Cần MATLAB R2025a có LTE Toolbox, Python 3.12 và model
`artifacts/models/openvino_comparison/best_student.onnx` với contract
`configs/pusch_student_contract.json`. Model đã export nên không cần build lại
hay cài ONNX converter cho MATLAB. Từ thư mục gốc project, PowerShell:

```powershell
# Chỉ tạo môi trường nếu project chưa có .venv.
python -m venv .venv
& .venv/Scripts/python.exe -m pip install numpy scipy onnxruntime matplotlib
```

Môi trường dùng cho lần đo: NumPy 1.26.4, ONNX Runtime 1.30.0,
Matplotlib 3.11.2. Runtime CPU một thread, batch 1, kiểm tra SHA-256 của model.
Nếu dùng Python khác, truyền `Python="C:/path/to/python.exe"`.
MATLAB dùng Python OutOfProcess; restart MATLAB nếu phiên hiện tại đã load
một môi trường Python khác hoặc chế độ InProcess.

### Chạy và vẽ diagram

Trong MATLAB, tại thư mục gốc project:

```matlab
addpath('matlab')
summary = benchmark_pusch_rb();
```

Lần đo trong báo cáo chạy MATLAB một computational thread để ổn định native
runtime. Máy này vẫn có một số lần MATLAB lỗi heap ngay khi khởi động;
lần sweep đầy đủ và phiên xác minh artifact đều kết thúc với exit code 0.
Nếu gặp lỗi startup, khởi động lại MATLAB; dữ liệu sweep đã lưu được giữ nguyên.
Có thể chạy và vẽ từ PowerShell mà không mở editor MATLAB:

```powershell
& 'C:/Program Files/MATLAB/R2025a/bin/matlab.exe' -singleCompThread -batch "addpath('matlab'); benchmark_pusch_rb();"
```

Mặc định chạy lần lượt **6, 15, 25, 50, 75, 100 RB**, SNR **0, 10, 20 dB**,
20 seed **5000:5019**, EVA 70 Hz. 360 trial, mỗi trial so sánh cả ba phương pháp:
LS, LMMSE, `best_student.onnx`. Lần chạy có sẵn lưu ở
`artifacts/results/pusch_rb/`. Chương trình chặn ghi đè `results.mat`.

Từ PowerShell, vẽ một hình duy nhất có một hàng cho từng RB:

```powershell
& .venv/Scripts/python.exe src/deployment/plot_pusch_results.py --summary artifacts/results/pusch_rb/summary.csv --output artifacts/results/pusch_rb
```

Chỉ ba artifact: `results.mat` (từng seed, cấu hình, provenance, các kiểm tra),
`summary.csv` (54 dòng tổng hợp) và `rb_comparison.png` (NMSE, BLER, latency).
Hình không tự chạy lại mô phỏng. Muốn đổi RB/seed/SNR:

```matlab
summary = benchmark_pusch_rb(RB=[6 25 100], SNRdB=[0 10 20], ...
    Seeds=6000:6099, Output="artifacts/results/pusch_rb_more_seeds");
```

RB phải là số nguyên từ 1 đến 100 với các thừa số nguyên tố chỉ gồm 2/3/5,
phù hợp kích thước DFT của LTE PUSCH. Model vào `[1,7,12*RB,2]`, ra
`[1,2,12*RB,14]`. Các RB đang đo là **số RB cấp cho PUSCH trong cell 100 RB**,
không phải sáu băng thông cell khác nhau. Allocation liên tục, đặt giữa băng,
không hopping. Giữ cell cố định giúp tách ảnh hưởng kích thước inference.

### Phương pháp và cách đọc

- PUSCH có payload UL-SCH thật: QPSK, `I_TBS=6`, RV=0, turbo decoder 5 vòng,
  SISO, normal CP, TDD config 0, PUSCH ở sf3, noisy past SRS ở sf2 (age 1 ms).
  Không có HARQ combining hoặc UCI. TB size thay đổi theo RB.
- Cùng RB/seed/SNR: ba receiver nhận cùng waveform, DM-RS, payload và AWGN.
  Giữa các SNR giữ nguyên fading/payload/standard-normal noise. Giữa các RB,
  cùng seed fading nhưng payload và noise vector được sinh cho kích thước mới.
- LS nội suy tuyến tính giữa hai DM-RS, giữ biên theo pilot gần nhất.
  LMMSE dùng hai DM-RS cùng mẫu SRS thật nằm trong allocation; covariance
  PDP × Jakes và noise variance biết từ simulator. Solve bằng thin factor,
  cached theo RB/SNR. Không đưa kênh truth vào estimator.
- Student dùng DM-RS + SRS nội suy vào đúng allocation, chuẩn hóa bằng RMS
  của noisy DM-RS; metadata SNR/Doppler biết từ simulator. SRS ngoài vùng
  sounding được kéo dài nearest ở biên. Output hoàn nguyên RMS trước decode.
- NMSE chấm trên PUSCH data RE, báo `10*log10(mean(NMSE linear))`.
  BLER từ CRC, kèm khoảng tin cậy Clopper–Pearson 95%. BER sau UL-SCH decode.
  `ActiveGoodputMbps` tính trên 1 ms PUSCH, không phải goodput theo lịch TDD.
- `EstimatorUs` là mean thời gian estimator sau warmup, gồm normalization và
  MATLAB–Python transfer của student. Không gồm load model, covariance/setup
  LMMSE, waveform/channel generation, SC-FDMA demodulation và trích pilot chung.
  `LatencyUs` gồm thêm MMSE equalization + PUSCH/UL-SCH decode. Repeats được
  trung bình trong mỗi seed, không tính thành seed độc lập. Thứ tự ba estimator
  xoay theo seed/SNR. CSV có thêm p50/p95 của thời gian trung bình mỗi seed.
- Trước khi đo mỗi RB: kiểm tra static noiseless LS khớp perfect channel và
  decode đúng toàn bộ bit/CRC; kiểm tra thin LMMSE khớp dense Wiener trên
  subset quan sát. ONNX kiểm tra shape/finiteness mỗi lần gọi.

20 seed/điểm phù hợp benchmark thăm dò; zero BLER không chứng minh không lỗi
(upper CI vẫn dương). LS không dùng SRS; LMMSE/student có SRS và metadata nên
đây là so sánh pipeline. Student train pilot-only còn benchmark có payload;
lineage teacher/student vẫn `declared_unverified`. LMMSE giả định WSSUS và
noise RE độc lập, chưa mô hình hóa đầy đủ ICI. Latency là số đo trên máy này.

Diagram: ![So sánh từng RB](../artifacts/results/pusch_rb/rb_comparison.png)

### Kết quả đã chạy ngày 03/10/2026

Sweep hoàn tất thành công trong khoảng 119 giây (không gồm startup MATLAB),
360 trial / 1080 kết quả pipeline / 54 dòng summary. Static noiseless receiver
và kiểm tra dense/low-rank LMMSE đã qua ở cả sáu RB; toàn bộ metric hữu hạn.

NMSE tại SNR 10 dB, đơn vị dB (thấp hơn tốt hơn):

| RB | LS | LMMSE | best_student.onnx |
|---:|---:|---:|---:|
| 6 | -7.42 | -20.73 | -16.16 |
| 15 | -8.90 | -24.44 | -17.79 |
| 25 | -8.92 | -25.68 | -18.47 |
| 50 | -8.79 | -26.98 | -18.06 |
| 75 | -9.02 | -28.90 | -18.08 |
| 100 | -9.29 | -30.18 | -18.51 |

Student tốt hơn LS khoảng 8.7–9.5 dB NMSE ở SNR 10 dB và chạy được đủ sáu
kích thước. LMMSE có NMSE thấp nhất trong toàn bộ 18 điểm RB/SNR của sweep,
với giả định biết PDP/Doppler/noise. Student và LMMSE có cùng BLER quan sát:
ở SNR 10 dB, 6 RB có 1/20 TB lỗi, các RB khác 0/20; ở SNR 20 dB cả ba
pipeline đều 0/20. Upper CI 95% của 0/20 vẫn khoảng 16.8%.

Tại SNR 10 dB, latency estimator mean: LS khoảng 47–427 µs, LMMSE 54–216 µs,
student qua MATLAB–Python khoảng 28.4–33.9 ms. LMMSE đã cache factorization;
student bao gồm giao tiếp OutOfProcess và chuyển tensor, nên đây là latency
của cách tích hợp hiện tại, chưa phải phép đo ONNX session thuần. Không suy
ra model cần 28–34 ms nếu deploy trực tiếp bằng ONNX Runtime C++/Python.

## Thống kê sai / kênh thay đổi và ONNX trực tiếp

Dùng lại ba file source hiện có; không thêm benchmark script mới.
Suite cố định, không retrain hoặc chọn checkpoint theo kết quả:

| Scenario | Kênh thực | PDP LMMSE giả định | Doppler giả định | SNR giả định |
|---|---|---|---:|---|
| Matched | EVA, 70 Hz | EVA | 70 Hz | đúng |
| Noise+6dB | EVA, 70 Hz | EVA | 70 Hz | thực +6 dB |
| Doppler stale | EVA, 300 Hz | EVA | 70 Hz | đúng |
| PDP narrow | EVA, 70 Hz | EPA | 70 Hz | đúng |
| PDP shift | ETU, 70 Hz | EVA | 70 Hz | đúng |
| Joint stale | ETU, 300 Hz | EVA | 70 Hz | thực +6 dB |

SNR +6 dB nghĩa là noise variance giả định nhỏ hơn thực khoảng 4 lần.
**AI cũng nhận SNR/Doppler bị sai như LMMSE**, không được cấp metadata oracle.
LS/LMMSE/student dùng cùng noise variance giả định khi equalize/decode.
`LMMSE oracle` là mốc riêng dùng PDP/Doppler/noise đúng từ simulator, không
được coi là receiver tự ước lượng được các thống kê này. AI không có feature
PDP, nên sai PDP chỉ tác động trực tiếp vào covariance LMMSE.

Đây là thay đổi phân bố kênh giữa các scenario với estimator giữ thống kê cũ;
không mô phỏng một cú chuyển PDP đột ngột giữa SRS và PUSCH trong cùng trial.
ETU có delay dài và có thể tạo residual ISI/ICI với normal CP; mốc oracle
WSSUS cũng chịu giới hạn này. Kiểm tra đường giải mã không nhiễu dùng **EPA
tĩnh**; dense/low-rank LMMSE được kiểm tra riêng cho mọi covariance thực/giả định.
Matched LMMSE và oracle phải có weights trùng nhau trước sweep.

Từ thư mục gốc project, PowerShell:

```powershell
& 'C:/Program Files/MATLAB/R2025a/bin/matlab.exe' -singleCompThread -batch "addpath('matlab'); benchmark_pusch_rb(Experiment='robustness',SNRdB=[5 10],Seeds=6000:6049,Warmup=1,Repeats=1,Output='artifacts/results/pusch_robustness');"
& .venv/Scripts/python.exe src/deployment/pusch_onnx_runtime.py --benchmark-mat artifacts/results/pusch_robustness/results.mat --output artifacts/results/pusch_robustness/onnx_direct.csv
& .venv/Scripts/python.exe src/deployment/plot_pusch_results.py --summary artifacts/results/pusch_robustness/summary.csv --output artifacts/results/pusch_robustness
```

Nếu thư mục kết quả đã tồn tại, đổi `Output` và các đường dẫn Python tương ứng.
Suite: sáu RB × sáu scenario × hai SNR × 50 seed = **3600 trial**, 14400 kết quả
pipeline, **288 dòng summary**. Tất cả nằm trong một thư mục, chỉ năm artifact:
`results.mat`, `summary.csv`, `onnx_direct.csv`, `robustness.png`, `direct_latency.png`.

`results.mat` chứa từng seed, scenario, cấu hình, checks, contract model, cùng
`directInputs`: một tensor float32 chuẩn hóa thật tại Matched/seed 6000/SNR 5 dB
cho mỗi RB. Lệnh Python đọc trực tiếp các tensor này bằng SciPy, đo **trong
tiến trình Python độc lập khi MATLAB đã thoát**, không dùng mẫu random hoặc IPC.
Layout MATLAB `[2,K,7]` được chuyển thành `[1,7,K,2]` và kiểm tra native session
khớp bitwise với wrapper. Dùng cùng ONNX SHA-256, CPUExecutionProvider, batch 1,
một thread, 20 warmup và 500 lần đo/RB. Đổi thứ tự đo session/wrapper theo lần
lặp để giảm drift. CSV có mean/p50/p95/p99 của `session.run` và mean wrapper
Python; không gồm load model hay chuẩn bị feature vật lý/chuẩn hóa RMS.
Đây là timing lặp trên một tensor/RB, không phải CI theo 500 kênh độc lập.

Diagram `robustness.png` có một hàng cho từng RB, NMSE tại SNR 10 dB và BLER
tại SNR 5 dB (vùng khó hơn), kèm mốc oracle và CI BLER 95%. Diagram
`direct_latency.png` tách ONNX session, wrapper Python và estimator qua
MATLAB–Python; so cùng LS/LMMSE đã cache covariance/setup. Các phạm vi timing
khác nhau được ghi rõ để không coi ONNX session là toàn bộ receiver.

Trong dòng `Algorithm=LMMSE`, CSV có `StudentBetterBlocks` (AI CRC đúng,
LMMSE CRC sai) và `LMMSEBetterBlocks` (ngược lại) trên **cùng seed**. `PairedP`
là exact McNemar/binomial hai phía trên các cặp bất đồng; `PairedPBonferroni`
điều chỉnh đồng thời cho 72 điểm scenario/RB/SNR. Các cột này ở thuật toán
khác là giá trị mặc định, không dùng để suy luận. Không kết luận BLER AI tốt
hơn chỉ từ NMSE thấp hơn hoặc vài lỗi ít hơn. 50 seed vẫn là khảo sát có giới
hạn; 0/50 có upper CI 95% khoảng 7.1%. Model lineage vẫn declared_unverified.

### Kết quả robustness đã chạy ngày 03/10/2026

Sweep đầy đủ và ONNX trực tiếp đã hoàn tất. 288 dòng summary đều có 50 trial,
metrics hữu hạn, CI chứa BLER point estimate. Phép kiểm định paired và
Bonferroni đã đối chiếu với SciPy. Native ONNX khớp bitwise với wrapper ở cả
sáu RB. Mỗi trường hợp/RB đều qua kiểm tra covariance và đường giải mã EPA.

Số TB lỗi trên **50 trial**, tại **100 RB / SNR 5 dB**:

| Scenario | LS | LMMSE giả định | Student | LMMSE oracle |
|---|---:|---:|---:|---:|
| Matched | 23 | 2 | 5 | 2 |
| Noise+6dB | 34 | 5 | 6 | 2 |
| Doppler stale | 24 | 0 | 4 | 0 |
| PDP narrow | 23 | 35 | 5 | 2 |
| PDP shift | 23 | 49 | 3 | 2 |
| Joint stale | 33 | 50 | 3 | 0 |

Student có lợi ích rõ khi prior PDP bị sai/thiếu delay paths, đặc biệt ở RB
lớn: ở PDP shift/100 RB/5 dB có **46 cặp AI đúng, LMMSE sai**, không có cặp
ngược lại; p đã điều chỉnh 72 phép so sánh khoảng **2.05e-12**. Joint stale ở
cùng RB/SNR có 47 cặp thuận AI, không có cặp ngược lại (p điều chỉnh ~1.02e-12).
Tổng cộng 18/72 điểm có chênh lệch paired BLER thuận AI sau Bonferroni 5%,
đều trong ba nhóm sai PDP/shift/joint. Sai SNR hoặc Doppler riêng lẻ không
chứng minh AI hơn LMMSE; NMSE của LMMSE vẫn tốt hơn ở những nhóm đó.

Điều này chứng minh lợi ích **so với LMMSE giữ prior sai** trong suite đã đo,
không chứng minh AI vượt LMMSE có thống kê đúng hoặc LMMSE thích nghi online.
Ngay ở Matched, oracle/LMMSE có NMSE tốt hơn student. Ở Joint stale 100 RB/5 dB,
AI cũng giảm lỗi quan sát so với LS từ 33/50 xuống 3/50; CSV chỉ kiểm định
paired AI–LMMSE, không có phép kiểm định AI–LS trong family này.

Thời gian ONNX session trong Python riêng, đơn vị **ms**:

| RB | Mean | p95 | p99 |
|---:|---:|---:|---:|
| 6 | 0.156 | 0.174 | 0.219 |
| 15 | 0.238 | 0.268 | 0.311 |
| 25 | 0.317 | 0.362 | 0.414 |
| 50 | 0.517 | 0.573 | 0.668 |
| 75 | 0.719 | 0.773 | 0.837 |
| 100 | 0.923 | 0.987 | 1.078 |

Đường MATLAB–Python vẫn khoảng vài chục ms; phần lớn độ chậm trước đây đến
từ cách tích hợp. Tuy vậy ONNX core vẫn chậm hơn LS/LMMSE đã cache trong phép
đo này. 100 RB có p99 >1 ms ngay ở core, chưa gồm chuẩn hóa và giải mã, nên
không kết luận receiver đạt deadline 1 ms. Đây là số đo CPU một thread trên
máy hiện tại, không phải worst-case realtime guarantee.

![Chất lượng theo RB khi thống kê sai](../artifacts/results/pusch_robustness/robustness.png)
![Tách latency ONNX và giao tiếp](../artifacts/results/pusch_robustness/direct_latency.png)

## Đánh giá

Prompt gốc khoảng **7/10**: mục tiêu, các trục sweep, seed pairing và mô-đun
đầu ra được nêu rõ. Tuy nhiên, chưa thể dùng nguyên văn để cam kết một hệ
thống production hoặc một phép kiểm thử conformance đầy đủ. Các sửa đổi cần thiết:

1. **API:** `lteRMCOpt` không phải API công khai có trong LTE Toolbox R2025a.
   Framework dùng `lteRMCUL`, rồi phát UL-SCH/PUSCH và DM-RS bằng các API native.
   Các FRC A3-4/A3-5/A3-7 tương ứng 25/50/100 RB và QPSK, rate mục tiêu 1/3.
   FRC được định nghĩa trong TS 36.104; cần thêm TS 36.212 cho mã hóa UL-SCH.
2. **Throughput:** nếu thời gian tính bằng giây, Mbps = bits/seconds × 10^-6.
   Nếu thời gian tính bằng ms, hệ số phải là 10^-3. Prompt đã trộn hai đơn vị.
   Ngoài ra phải phân biệt thời gian subframe UL và toàn bộ lịch TDD.
3. **LMMSE:** biết thống kê PDP/Doppler/noise khác với biết kênh tức thời.
   Dùng `H_true` làm đầu ra là perfect-CSI receiver, không phải estimator LMMSE.
   LMMSE dùng covariance WSSUS/Jakes ở đây cũng không phải upper bound tuyệt đối
   cho waveform có ICI, filter hữu hạn và mô hình GMEDS hữu hạn.
4. **ONNX:** tên file không đủ xác định tensor layout, thứ tự đặc trưng, chuẩn hóa
   và đơn vị đầu ra. Contract kèm SHA-256 phải kiểm tra trước sweep.
5. **Seed:** một khoảng seed khai báo chỉ chứng minh không giao nhau với khoảng
   được khai báo. Muốn khẳng định không leakage phải có lineage thực tế của cả
   teacher và student, kể cả validation/tuning và các SeedOffset khi tạo dữ liệu.
6. **CI:** BLER lấy một TB trên mỗi seed độc lập nên có thể dùng Clopper–Pearson.
   Các bit trong TB đã mã hóa có tương quan; CP trên tổng bit chỉ là khoảng
   danh nghĩa theo giả định iid. Không được gọi đó là coverage chính xác.
   Mean(NMSE dB) khác với dB(mean(NMSE linear)); cần công bố cả hai.
7. **Tính công bằng:** LS dùng hai DM-RS; student có thêm SRS quá khứ và metadata
   SNR/Doppler. LMMSE mặc định cũng nhận SRS quá khứ. Đây là so sánh ba pipeline
   trên cùng quan sát được thu, nhưng LS không khai thác tất cả thông tin đó.
   Không suy diễn rằng khác biệt chỉ do năng lực thuật toán trên cùng pilot.

Tài liệu API chính thức:
[lteRMCUL](https://www.mathworks.com/help/lte/ref/ltermcul.html),
[ltePUSCHDecode](https://www.mathworks.com/help/lte/ref/ltepuschdecode.html),
[lteULSCHDecode](https://www.mathworks.com/help/lte/ref/lteulschdecode.html),
[lteFadingChannel](https://www.mathworks.com/help/lte/ref/ltefadingchannel.html),
[lteULPerfectChannelEstimate](https://www.mathworks.com/help/lte/ref/lteulperfectchannelestimate.html),
[lteSRS](https://www.mathworks.com/help/lte/ref/ltesrs.html).

## Thiết kế đã triển khai

- SISO, một layer/codeword, normal CP, TDD config 0, không UCI, không HARQ
  combining/retransmission. Một trial là một khung 10 ms với một TB mới.
- SRS ở absolute subframe 12 (UL sf2), PUSCH ở 13 (UL sf3). Lịch cell/UE SRS
  được tìm qua LTE Toolbox; sf3 phải không phải cell SRS occasion. Các UL khác
  không truyền payload. SRS dùng 24/48/96 RB ở cell 25/50/100 RB, comb 2;
  phần biên không được sounding được kéo dài nearest sau nội suy tuyến tính.
- Sweep Cartesian 5/10/20 MHz × EPA/EVA/ETU × 5/70/300 Hz × SNR -5:5:30 dB.
  Một số tổ hợp profile/Doppler là stress test, không phải mỗi tổ hợp đều là
  test case conformance tiêu chuẩn.
- Một seed tạo đúng một TB, một noisy PUSCH và một noisy past SRS; ba thuật
  toán dùng cùng dữ liệu đó. Payload và AWGN dùng private streams riêng.
  Giữa các SNR, giữ cả fading, payload và standard-normal noise; chỉ đổi biên
  độ nhiễu. CI tại từng SNR dùng seed độc lập, không gộp các SNR thành sample.
- SNR là tỷ số công suất RE đơn vị so với AWGN, trước instantaneous fading.
  Noise variance ở waveform = variance RE / Nfft. Perfect timing lấy từ
  channel filter delay; không benchmark acquisition hoặc CFO estimation.
  Cả ba receiver dùng noise variance biết từ simulator; student còn được
  cấp metadata SNR/Doppler. Không đo sai số ước lượng các metadata này.
- Ground truth `lteULPerfectChannelEstimate` chỉ đi vào phép chấm NMSE.
  LMMSE lấy delay/PDP từ channel info, không dùng PathGains tức thời hoặc truth.
- LMMSE dùng covariance tách frequency/time và thin eigenfactor; solve hệ
  có hạng nhỏ bằng Cholesky. Noise trên LS SRS được whitening theo biên độ
  reference sequence. Có thể đặt `cfg.LMMSE.UsePastSRS=false` để thử DM-RS-only.
- ONNX CPU inference dùng môi trường Python hiện có và ONNX Runtime chạy
  OutOfProcess để tách native DLL khỏi MATLAB, không
  cần cài MATLAB ONNX converter. Input `[1,7,K,2]`, output `[1,2,K,14]`.
  Chuẩn hóa DM-RS/SRS bằng RMS chỉ từ DM-RS nhận, rồi hoàn nguyên đầu ra.
  Contract đã đối chiếu với checkpoint student; model hash ngăn tráo model
  trong các lần chạy sau.
- NMSE chấm trên PUSCH data RE. Báo cáo cả mean dB và dB of mean linear.
- Goodput chính dùng tổng thời gian **10 ms mỗi trial**, bao gồm DL/special/
  idle và SRS. `ActiveULThroughputMbps` dùng 1 ms/TB. Goodput của lịch thưa này
  không phải peak system throughput khi tất cả UL subframe được sử dụng.
- Latency trung bình là thời gian warmed estimation + MMSE equalization +
  PUSCH/UL-SCH decoding, microsecond/TB. Có latency estimator riêng; không gồm
  loading model, factor covariance, tạo channel/truth, SC-FDMA demodulation
  chung hoặc past-SRS acquisition. ONNX latency có cả MATLAB/Python transfer,
  normalization, giao tiếp giữa tiến trình và inference. Thứ tự chạy estimator được xoay theo trial.
- Clopper–Pearson BLER; throughput CI là biến đổi chính xác từ BLER CI khi
  TB/duration cố định. Student-t CI cho mean per-trial NMSE dB và latency;
  số lần timing lặp chỉ được trung bình trong từng seed, không tăng n giả tạo.
  BER có CP danh nghĩa và t CI theo tỷ lệ lỗi trên từng seed, được ghi riêng.

## Chạy

Từ thư mục gốc project trong MATLAB:

```matlab
addpath('matlab')
cfg = config_lte_tdd_pusch();
disp(cfg.ONNX.PythonExecutable)
```

Môi trường Python cần `numpy`, `onnxruntime` và `matplotlib`. Nếu MATLAB đã load Python
khác với đường dẫn cấu hình, restart MATLAB trước khi chạy. Framework không
âm thầm đổi môi trường Python đang được load.

Kiểm tra acceptance:

```matlab
tests = runtests('matlab/test_pusch_benchmark.m');
assertSuccess(tests)
```

Sweep nhỏ trên toàn bộ không gian bandwidth/profile/Doppler:

```matlab
cfg = config_lte_tdd_pusch();
cfg.SNRdB = [0 20];
cfg.TestSeeds = 5000:5002;
cfg.WarmupRuns = 1;
cfg.LatencyRepeats = 1;
results = run_pusch_benchmark(cfg);
```

Đây là 162 trial độc lập theo từng scenario/SNR và 486 kết quả pipeline;
54 điểm scenario/SNR, 162 dòng summary, 27 hình. Ba seed chỉ đủ kiểm tra luồng,
không đủ kết luận chất lượng hoặc latency. Full default là 216 điểm × 1001
seed = 216216 trial, mỗi pipeline timing ba lần; nên ước lượng chi phí từ
sweep nhỏ trước khi chạy đầy đủ.

```matlab
cfg = config_lte_tdd_pusch();
% Sửa TrainingSeeds/ValidationSeeds theo lineage đã kiểm chứng của model.
% Chỉ đặt provenance thành verified sau khi có bằng chứng cho cả teacher/student.
results = run_pusch_benchmark(cfg);
```

Output nằm trong `artifacts/results/pusch_benchmark/<RunName>/`:
`results.mat` chứa cấu hình, metadata và từng sample/seed; `summary.csv` chứa
metrics/CI; `config.json` chứa cấu hình; các PNG chứa NMSE, BLER, goodput,
latency với error bars. Kết quả không ghi đè một thư mục run đã tồn tại.

Trên Windows, bước vẽ mặc định được chạy tự động trong một tiến trình Python
ẩn (`PlotExecutionMode="separate-process"`, `PlotBackend="python"`). Matplotlib
Agg đọc `summary.csv` đã lưu; không load ONNX hoặc dùng renderer MATLAB.
Máy hiện tại từng gặp native heap corruption và tiến trình treo khi render
bằng MATLAB. Renderer thay thế đã xuất đủ 27 hình, giữ nguyên số liệu/CI.
Tách tiến trình cũng bảo vệ dữ liệu số nếu renderer gặp lỗi.

Vẫn có thể dùng đồ họa MATLAB: chọn `cfg.PlotBackend="matlab"`. Với chế độ
separate-process, cần khả năng mở thêm một phiên MATLAB theo license hiện có.
Launcher ẩn được triển khai bằng .NET cho Windows. Với OS khác, chọn backend
matlab/current-process và sửa PythonExecutable cho OS đó, hoặc gọi trực tiếp
script Python `src/deployment/plot_pusch_results.py` trên CSV đã lưu.

Có thể xuất tiếp sau lỗi render mà không chạy lại mô phỏng:

```matlab
render_pusch_plots(fullfile(results.OutputDirectory,'results.mat'))
```

`SkipExistingPlots=true` mặc định giữ các PNG đã có; đặt false nếu muốn vẽ lại
các hình sau khi sửa bảng hoặc style. Khi tắt SaveResults, chọn current-process
để xem hình trực tiếp hoặc tắt MakePlots. Các setting này được kiểm tra trước
sweep để không phát hiện lỗi cấu hình sau khi chạy một thí nghiệm dài.

## Giới hạn trước khi dùng làm báo cáo chính thức

Checkpoint hiện có không lưu dataset manifest/seed lineage đầy đủ. Vì thế
`SeedProvenance=declared_unverified` là mặc định và phải giữ nếu chưa truy lại
dữ liệu huấn luyện teacher/student. Kiểm tra giao seed vẫn chạy bắt buộc.
Không có kết luận “zero leakage” chỉ từ việc chọn seed 5000–6000.

Model đã được train trên pilot-only waveform 20 MHz với crop 300/overlap 48.
Benchmark này dùng payload waveform và direct full-band inference ở mỗi băng
thông. Kích thước động chạy được không chứng minh distribution generalization;
khác biệt ở biên hoặc ICI cần được báo cáo. Chưa benchmark GPU, MIMO, extended
CP, phân bổ PRB từng phần/hopping, scheduling động, carrier aggregation,
HARQ throughput, inter-cell interference hoặc bộ test conformance đầy đủ.

Các CI latency là CI t xấp xỉ của mean theo sample trên máy chạy benchmark,
không phải bảo đảm thời gian thực; máy bận hoặc thermal drift có thể gây
tương quan timing. Muốn kết luận BLER thấp phải tăng số seed và công bố số
block errors. Với zero error, CP upper bound vẫn dương.
