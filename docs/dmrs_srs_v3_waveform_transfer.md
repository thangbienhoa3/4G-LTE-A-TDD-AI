# Tái sử dụng dữ liệu waveform cho DMRS/SRS V3

Ngày thực hiện: 18/10/2026. Branch: `codex/dmrs-srs-v3`.

## Dữ liệu đã tìm và lựa chọn

Đã tìm thấy trên Google Drive:

- [PUSCH/pusch_payload_full](https://drive.google.com/drive/folders/1MIjWkVGCaVrZlZ-uVhWXx9JXXGBG6uOM):
  43 shard HDF5, chia train/val/test, tên file có allocation 6/15/25/50/75/100 PRB.
- [4G-LTE-A-AI/data](https://drive.google.com/drive/folders/1HlBC-OYpa-G6bpo-iAOm-LhIg2JVjAU3):
  bộ train/val/test cũ và thư mục `siso_h5_offset1000`.

Lượt train này dùng **toàn bộ allocation 25 PRB** của bộ PUSCH: 3 shard train
và mỗi split val/test một shard. Đã tải và xác minh SHA256 ở cả máy local và
Colab; manifest ở `experiments/dmrs_srs_v3_waveform_data.json`.

| Split | Mẫu | Seed độc lập | Seed ID |
|---|---:|---:|---|
| Train | 5.600 | 700 | 22001–22700 |
| Validation | 1.200 | 150 | 22701–22850 |
| Test | 1.200 | 150 | 22851–23000 |

Một seed có 8 mẫu. Các cặp split không giao seed. Seed có thể trải qua hai
shard liên tiếp trong cùng train; cấm lặp cặp `(seed_id, sample_in_seed)`.
Đã kiểm tra seed của cả ba split trước optimize; test target chỉ được nạp
sau khi chọn checkpoint bằng validation trong lượt train chính.

Đây là dữ liệu waveform MATLAB có payload UL-SCH/QPSK, cell 100 RB, allocation
25 RB bắt đầu tại PRB 37, normal CP, TDD config 0. Không phải dữ liệu đo OTA.
Các allocation còn lại được tìm thấy nhưng chưa train/đánh giá trong lượt này.
Không dùng bộ benchmark/test-only làm train.

## Quyết định lớp chuyển

Đã đối chiếu `generate_siso_channel_data.m`, `lte_siso_contract.m`,
`generate_lte_benchmark_data.m`, loader v2 và tài liệu fine-tune. Adapter mới
`src/data/legacy_history_adapter.py` giữ nguyên contract V3 và không thêm tham số.
Chỉ nhận source hash đã audit
`440748b7f6c5bf02e1e389d7947307a6c6b73ed1d1f9de2aad35ce2a8a854226`,
cùng cấu hình và các định nghĩa scaling/noise/interpolation đã kiểm tra.
Generator hiện tại cũng ghi nhận hash này trong quy tắc tương thích resume.
Cấu hình khác hoặc thiếu metadata phải dừng, không suy đoán âm thầm.

| Dữ liệu v2 | Feature V3 |
|---|---|
| LS Re/Im, hai pilot 3/10 zero-based | `dmrs[:, :, 0:2, :, :]` |
| `metadata/noise_variance_scaled` | noise ở cả hai pilot, cùng total complex variance |
| LS và noise | `max(mean_K(abs(LS)^2)-noise, 0)` riêng mỗi pilot |
| SRS Re/Im đã nội suy | Chỉ lấy lại giá trị tại RE comb đo gốc |
| Seed, profile, Doppler, timestamp | Ghép tối đa bốn SRS quá khứ cùng trajectory |
| `metadata/doppler_hz` | Doppler Hz; không đổi thành SNR |

SRS cấu hình `BWConfig=BW=HoppingBW=FreqPosition=TxComb=0`, một port.
Theo [TS 36.211 §5.5.3.2, bảng 5.5.3.2-4](https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/11.01.00_60/ts_136211v110100p.pdf),
`m_SRS,0=96`, `N_0=1`: `k0=(floor(100/2)-96/2)*12=24` và 576 RE.
Comb trên active UL grid zero-based là `24,26,...,1174`. Giao với allocation
`444..743` cho local indices `0,2,...,298`: **150 RE đo/mỗi event**.
Các RE giữa comb có mask 0. Đã kiểm tra quy tắc midpoint trên các batch đọc:
giá trị nội suy giữa hai điểm đo phải bằng trung bình hai điểm, trong sai số
float32. Không coi 300 giá trị nội suy là 300 phép đo.

MATLAB local không khởi động thành công trong hai lần kiểm tra; vì vậy không
ghi nhận đã chạy `lteSRSIndices`. Chỉ số trên được đối chiếu chuẩn và số học
của dữ liệu thực, thay vì gán kết quả chạy toolbox chưa có.

## Khôi phục history và đơn vị

`simulate()` dùng cùng channel Seed/profile/Doppler trong một trajectory,
đặt `channel.InitTime` theo subframe tuyệt đối. `makePlan()` đặt các lần SRS
cách nhau 20 ms; noise dùng substream riêng. Vì vậy có thể ghép các **đo đạc
đã tồn tại**, sau khi sắp xếp timestamp trong từng seed, không ghép hàng xóm
theo thứ tự HDF5 đã shuffle. Không ghép giữa train/val/test và không đọc target
để tạo feature. Một bản ghi tương lai không được thay đổi input quá khứ.

Mỗi bản ghi đã chia theo RMS LS riêng. Khi lấy SRS từ bản ghi `p` cho mẫu `i`:

```text
H_p trong đơn vị mẫu i = H_p_normalized * RMS_p / RMS_i
noise/power_p trong đơn vị mẫu i *= (RMS_p / RMS_i)^2
```

Trong code, RMS trên bao gồm cả scale bổ sung từ `pack_observations`.
Ba slot thiếu được che mask; không lặp event gần nhất để lấp slot.
Histogram train: 700 mẫu có 1 event, 700 có 2, 700 có 3 và 3.500 có 4.

Metadata age cũ là chênh lệch đầu subframe. Adapter dùng inference ở cuối
subframe hiện tại, timestamp SRS ở tâm cửa sổ FFT demodulation. Đối chiếu mã
`lteSCFDMADemodulate.m` đã cài: Nfft=2048, CP cuối=144, Fs=30,72 MHz và
`fftStart=fix(144*0.55)=79`. Bù `+0,03544921875 ms` cho age cũ.
Các age history là khoảng 1,035/21,035/41,035/61,035 ms. Đây là quy ước tâm
cửa sổ nhận; receiver triển khai thật phải cung cấp timestamp tương ứng.

Noise và Doppler trong bộ này là **metadata mô phỏng biết trước**. Noise đã
kiểm tra với `10^(-snr_db/10)/rms_scale^2`; không chia đôi thành variance I/Q.
Channel power là estimate từ observation, không lấy `Y_target`. Chưa có bộ
ước lượng noise/Doppler thực tế hoặc kiểm tra sai số estimator ở lượt này.

## Training, so sánh và chi phí

Notebook thực thi:
[DMRS_SRS_V3_T4.ipynb](https://colab.research.google.com/drive/16Z1v3aQBUW2ui81yNYxCSYFd9U8jeEYQ).
Tiếp tục weights và BatchNorm buffers từ checkpoint V3 T4 của lượt trước,
khởi tạo AdamW mới; không resume optimizer cũ. Kiến trúc vẫn 5.340 tham số.

Kế hoạch cố định: FP32, batch 64, learning rate 1e-4, tối đa 40 epoch,
patience 8, freeze blocks và BN statistics hai epoch đầu, history dropout 20%,
clip gradient 1. Chọn best validation, giữ cả checkpoint ban đầu làm candidate.
Time cap 600 giây kiểm tra ở cuối epoch. Cache split trong CPU RAM để không
đọc lại HDF5 nén ở từng epoch, chỉ chuyển batch sang T4.

**Kết quả đã thực thi trên Tesla T4**, best validation ở epoch 38:

| Mô hình/ablation | Test NMSE dB của mean linear NMSE |
|---|---:|
| `best_student.onnx` gốc | −13,7260 |
| V3 T4 cũ, trước fine-tune waveform | −13,5386 |
| V3 sau fine-tune, full history | **−13,9398** |
| V3 sau fine-tune, chỉ SRS mới nhất | **−13,9542** |
| V3 sau fine-tune, không SRS | −13,4123 |

Full-history giảm mean linear NMSE **4,804%** so với baseline, tương ứng
0,2138 dB. Paired bootstrap 95% CI của `NMSE_V3 - NMSE_baseline` là
`[-0,00286251; -0,00131137]`, cluster theo 150 seed test. Độ cải thiện này áp
dụng cho bộ 25 PRB đã nêu; không suy ra kết quả trên các allocation khác.
Latest-only tốt hơn full-history khoảng 0,0144 dB: **chưa chứng minh lợi ích
của history 20 ms**. Không chọn lại checkpoint theo ablation test.

Chi phí đo được: 40 epoch, 3.520 optimizer steps, **45,314 giây train**;
**58,869 giây** toàn script gồm đọc/pack, train và đánh giá/export. Không tính
thời gian upload source, tải data và cài package vào wall time này. Peak memory
PyTorch CUDA allocated **125,58 MiB**; cache tensor CPU cho ba split **677,52 MiB**.
Peak CUDA này không gồm toàn bộ CUDA context hay RAM CPU. Đã tái sử dụng khoảng
264,2 MB HDF5 nén; không phát sinh lượt sinh dữ liệu MATLAB mới. Không đo điện
năng hoặc hoá đơn Colab.

Export ONNX sai lệch tối đa `1,19209e-6` so với PyTorch trên test, nhỏ hơn
ngưỡng `1e-5`. Sau khi tải về local đã kiểm tra source hashes, checkpoint,
`onnx.checker` và replay 8 mẫu test với đầy đủ history; sai lệch PyTorch/ONNX
local `8,34465e-7`, NMSE khớp file lỗi đã lưu trong tolerance.

Báo cáo đầy đủ: `experiments/dmrs_srs_v3_waveform_t4_metrics.json` và
`experiments/dmrs_srs_v3_waveform_t4_summary.json`. Checkpoint, ONNX, ZIP kết quả,
notebook đã chạy và log ở `artifacts/results/dmrs_srs_v3/waveform_t4_20261018/`.
ONNX SHA256: `5161d98bdddeb2d382f0462ee8f41144a2fb4b5cd35dc7980dccb687958e3708`.

Notebook replay sạch: `notebooks/dmrs_srs_v3_waveform_t4_colab.ipynb`, kèm
`waveform_replay_bundle.zip` trong thư mục kết quả. Bundle chứa đúng nguồn,
baseline và checkpoint V3 đầu vào, không chứa data hay URL tải có token.
Các cell code đã kiểm tra syntax; bản replay sạch chưa chạy lại toàn lượt.
Notebook Colab được liên kết ở trên là bản đã chạy thực tế.

Baseline `best_student.onnx` nhận nguyên tensor v2 gốc; không tái tạo SNR/age
cho baseline từ contract V3. Output được quy đổi scale trước khi chấm cùng
target. Có ablation V3 no-SRS/latest-only và baseline no-SRS. V3 full-history
có thêm các đo đạc quá khứ so với baseline một SRS; không diễn giải chênh lệch
như lợi ích riêng của kiến trúc. CI bootstrap theo 150 seed, không coi 1.200
mẫu trong cùng các trajectory là 1.200 quan sát độc lập.

Smoke CPU một epoch trước đó đã đọc đủ 8.000 mẫu và qua export/evaluation,
trong chế độ chỉ một SRS trước khi hoàn thiện causal join. Test đó đã được
chấm một lần; holdout của lượt cuối không hoàn toàn chưa từng được nhìn thấy.
Không chạy tìm hyperparameter hoặc chọn checkpoint theo test. Chưa đánh giá
BLER hay tính tổng quát sang allocation khác; chưa thay baseline triển khai.

## Ca kiểm thử tường minh

| Ca | Điều kiện/khẳng định |
|---|---|
| Comb | Đúng 576 RE toàn cell, 150 RE local; chỉ event đo có mask 1 |
| Noise/power | LS=1, noise=0,1 phải cho power=0,9; Doppler vẫn Hz |
| Timestamp | Age 1 ms cũ thành 1,035449 ms; history cũ thêm 20 ms |
| Causal join | Shuffle thứ tự vẫn chọn đúng quá khứ; sửa future không đổi past |
| RMS | RMS nguồn=1, đích=2: H giảm 2 lần, noise giảm 4 lần |
| Không dùng truth | Nhân target 73 lần không làm đổi bất kỳ tensor input |
| Baseline | Giữ nguyên v2 và phục hồi target scale đúng |
| Fail closed | Sai split/source/config/noise, midpoint hoặc trùng sample phải lỗi |
| Toàn pipeline | Training step CUDA, checkpoint roundtrip, ONNX dynamic axes/parity |

Local: 31 tests, 30 pass, skip CUDA vì PyTorch CPU. `compileall` và
`git diff --check` đã chạy. Colab: 31 tests, 30 pass bao gồm CUDA, skip fixture
HDF5 historical cũ; các test HDF5 adapter mới dùng fixture tự tạo và đều chạy.
Không thêm dependency. Các lesson đã xác minh trong `SKILL.md` được giữ nguyên;
padding history vẫn dùng mẫu số cố định 4.

## So sánh bổ sung với teacher `best.onnx`

Đã chạy `src/estimation/compare_history_teacher.py` trên đúng 1.200 mẫu test
25 PRB, 150 seed ở trên. Teacher được lấy từ
`artifacts/models/openvino_comparison/best.onnx`; đối chiếu số tham số và
forward với `artifacts/models/best.pt`. Cả teacher và student dùng contract
`lte_h5_v2` và nhận nguyên input v2. V3 dùng adapter/history đã mô tả.
Không train thêm hoặc chọn lại checkpoint trong phép so sánh này.

| Mô hình | Tham số học | Test NMSE dB | Conv/Linear MMAC, K=300 | ONNX CPU p50 / p95, ms |
|---|---:|---:|---:|---:|
| Teacher `best.onnx` | **21.404** | **−15,2750** | 11,194368 | 0,8605 / 0,9272 |
| `best_student.onnx` | 5.180 | −13,7260 | 2,438688 | 0,3154 / 0,3708 |
| V3 fine-tuned, full history | 5.340 | −13,9398 | 2,477184 | 0,5287 / 0,5636 |

Teacher tốt hơn V3 **1,3352 dB**, giảm mean linear NMSE **26,47%** so với V3.
CI 95% của `NMSE_V3 - NMSE_teacher`, bootstrap theo seed, là
`[0,00937116; 0,01217650]`, không cắt 0. Teacher cũng tốt hơn student gốc
1,5490 dB. Kết luận trước đó rằng V3 tốt hơn baseline chỉ áp dụng cho
`best_student.onnx`; **V3 hiện tại chưa đạt chất lượng của teacher**.

Đổi lại, teacher có **4,008 lần tham số**, khoảng **4,519 lần Conv/Linear MAC**
và latency CPU p50 **1,628 lần** V3 trong phép đo này. V3 có ít hơn teacher
khoảng 75,05% tham số. Không suy latency bằng tỷ lệ tham số: V3 có số tham số
gần student nhưng mất thêm thời gian cho xử lý/pooling nhiều tensor history.
Phép đo hiện tại chưa tách riêng chi phí từng operator.

MAC được đếm từ forward hooks trên Conv2d/Linear, batch=Rx=1. Đối chiếu công
thức teacher `37312*K+768`, student `8128*K+288`, V3 `8256*K+384` tại K=300.
Một MAC quy ước bằng hai FLOPs; bảng không đếm GroupNorm/BatchNorm, activation,
pooling, phép toán elementwise, packing hay memory traffic. Teacher C=32,
4 blocks, GroupNorm/SiLU; student/V3 C=16, 3 blocks, BatchNorm/ReLU. Vì khác
cả kiến trúc và lịch sử train, không quy toàn bộ lợi thế teacher cho số tham số.

Latency dùng ONNX Runtime CPUExecutionProvider tại máy local Windows, FP32,
một intra-op và inter-op thread, batch 1, K=300. Warmup 20 lần mỗi model,
200 lần đo mỗi model và luân phiên thứ tự chạy. Chỉ đo `session.run`; không
bao gồm tạo feature, kiểm tra input, đọc HDF5 hoặc chuyển device. Đây không
phải latency GPU T4. Không so sánh chi phí huấn luyện teacher vì không có
phép đo train teacher tương ứng.

Teacher tốt hơn V3 trong cả sáu nhóm Doppler được chấm, kể cả 0 Hz và 300 Hz.
Kết quả theo nhóm và hash model/dataset nằm trong
[`experiments/dmrs_srs_v3_teacher_comparison.json`](experiments/dmrs_srs_v3_teacher_comparison.json).
Lỗi theo mẫu được lưu tại
`artifacts/results/dmrs_srs_v3/teacher_comparison_20261018/errors.npz`.

Kiểm chứng: ONNX/checkpoint max absolute drift ở batch đầu lần lượt
`1,07288e-6` (teacher), `9,53674e-7` (student), `8,94070e-7` (V3), đều dưới
`1e-5`. Toàn bộ 1.200 lỗi student/V3/latest-only khớp lỗi đã lưu từ lượt T4
trong tolerance, giúp phát hiện sai scale hoặc thứ tự history. Script mới
đã chạy `compileall` và đánh giá tích hợp thành công. Đây là so sánh các
checkpoint hiện có, chưa cân bằng ngân sách fine-tune giữa teacher và V3.
