# Thí nghiệm DMRS + lịch sử SRS v3

Ngày thực thi: 18/10/2026. Branch: `codex/dmrs-srs-v3`.

Lượt tiếp theo đã tái sử dụng dữ liệu waveform PUSCH có sẵn trên Drive và
fine-tune V3 trên Colab T4. Xem [adapter, causal history, kiểm thử và kết quả](dmrs_srs_v3_waveform_transfer.md).
Các số liệu synthetic bên dưới được giữ lại như hồ sơ của lượt trước.

## Trạng thái và phạm vi

Đây là mô hình thử nghiệm có contract riêng, không thay thế `best_student.onnx`
hoặc adapter C/MATLAB hiện tại. Kết quả định lượng nằm trong
[`experiments/dmrs_srs_v3_metrics.json`](experiments/dmrs_srs_v3_metrics.json).
Checkpoint/ONNX và lỗi theo từng mẫu được lưu cục bộ dưới
`artifacts/results/dmrs_srs_v3/final_verified/`.

Trước thí nghiệm, workspace ở `main` có nhiều thay đổi chưa commit. Commit
`3f6b64b` lưu nguyên trạng mã nguồn/tài liệu đang có, gồm việc chuyển thư mục.
Các thay đổi của thí nghiệm nằm trong commit tiếp theo để review riêng.
Dataset, các model nhị phân, PDF và ZIP đang có được giữ nguyên trên đĩa;
không đưa gần 6,9 GB artifact chưa tracked vào Git. Bản diff gốc, Git status,
log và inventory file chưa tracked nằm trong
`artifacts/results/dmrs_srs_v3/preflight/`. Không đổi Git config toàn cục.

Đã đọc `AGENTS.md`, các tài liệu contract, reference model, fine-tune, thiết kế
test, generation và PUSCH benchmark trước khi sửa. Lúc bắt đầu chưa có
`SKILL.md` của project. Sau khi tái hiện và sửa lỗi coverage phụ thuộc độ dài
padding, đã thêm bài học có bằng chứng và regression vào `SKILL.md`.

## Contract và kiến trúc

| Input | Shape | Feature / đơn vị |
|---|---|---|
| DMRS | `[B,R,4,2,K]` | Re/Im H_LS, tổng complex noise variance, channel power estimate; hai thời điểm là symbol 3/10 |
| SRS | `[B,R,J,6,K]` | Re/Im H_SRS, mask nhị phân, age ms, noise variance, channel power estimate |
| Doppler | `[B,1]` | Hz, estimator cung cấp; không tự suy ra Doppler từ hai DMRS |
| Output | `[B,R,2,K,14]` | Re/Im đáp ứng kênh, cùng thứ tự trục với repo sau khi thêm Rx |

Mặc định `J=4`. ONNX hỗ trợ batch/Rx/history/K động. Các Rx dùng chung weights
nhưng xử lý độc lập; đây không phải mô hình kết hợp không gian MIMO. Chỉ hỗ trợ
một UE/một transmit port không precoding, normal CP, allocation liên tục và
không hopping PUSCH giữa hai slot. Receiver phải cung cấp cùng hệ tọa độ tần
số cho hai DMRS. Không tự đồng nhất SRS port với PUSCH layer.

Contract JSON và fingerprint ở `configs/dmrs_srs_history_v3.json`. Mỗi
checkpoint/ONNX mới lưu cùng fingerprint; loader từ chối checkpoint v2 hoặc
contract khác. Không sửa ý nghĩa bảy feature của model cũ.

`scatter_srs()` nhận subcarrier tuyệt đối trên active UL grid, đưa từng RE
thực đo vào allocation PUSCH. Receiver chịu trách nhiệm tính lịch SRS,
hopping, comb, bỏ truyền và tách chuỗi/port. Không suy ra mask từ SRS đã nội
suy, không lấy channel truth để tạo quan sát SRS.

`pack_observations()` tính một RMS từ noisy DMRS trên hai pilot/K của từng
sample/Rx. Chia H_DMRS/H_SRS cho RMS, noise/channel power cho RMS². Caller giữ
scale để hoàn nguyên output. Channel power ước lượng theo từng pilot/event:

```text
P_est = max(mean_observed(|H_LS|² - noise_variance), 0)
```

Đây là estimator đơn giản có thể sai khi noise estimate sai hoặc vùng quan
sát ít. Không nhận công suất kênh sạch từ nhãn. Noise variance phải ở miền
kênh sau chia pilot; tổng variance I+Q, không phải riêng một thành phần.
Nếu gain/pilot power giữa SRS và DMRS khác nhau, receiver phải hiệu chỉnh
trước bước này. Các thống kê scalar/RB được broadcast khi pack, không giả
định có estimator độc lập trên từng RE.

SRS được tổng hợp riêng theo từng tần số bằng trọng số:

```text
w = mask * exp(-age_ms/10) / (noise_variance_normalized + 0.1)
```

Tạo sáu feature gồm Re/Im trung bình có trọng số, coverage, tuổi trung bình,
log1p noise và log1p power. Nhánh DMRS dùng Re/Im và log1p hai thống kê công
suất. Ghép thêm Doppler/300 rồi đưa qua stem 11→16, ba residual block compact
và head correction 14 symbol. FiLM nhận noise, power, Doppler, tuổi SRS.
Output cộng baseline nội suy tuyến tính từ DMRS. Các hằng số 10 ms/0.1 là
prior thí nghiệm được ghi tường minh, chưa phải coherence time tối ưu.

Coverage là `min(số event hợp lệ tại RE / 4, 1)`, dùng capacity cố định để
thêm slot padding không thay đổi thông tin đo được. Test đã tái hiện việc
chia cho J động gây sai lệch 0.75 trước khi sửa.

Cách pooling này tiết kiệm hơn việc chạy backbone riêng trên từng event;
chưa có thử nghiệm chứng minh nó tối ưu chất lượng hoặc chi phí. Các phép
exp/reduce/log và tensor lịch sử vẫn làm tăng latency/memory so với v2.

Warm start sao chép block/head tương thích và các cột stem LS/SRS/Doppler.
Không nạp trọng số SNR vào noise/power. Các cột mới được khởi tạo zero;
FiLM giữ phần Doppler/age tương thích về vai trò, nhưng semantics tuổi đã
đổi nên không hứa output giống model cũ. Hai epoch đầu đóng băng block và
running statistics BatchNorm; sau đó fine-tune toàn mạng. Không dùng
teacher/distillation hoặc attention mới trong run đầu để hạn chế chi phí.

Mô hình cần đủ DMRS symbol 10 trước inference. Age là khoảng cách từ mốc
inference đến symbol SRS thực tế, không đồng nhất với tuổi theo đầu subframe
của dataset v2. Dữ liệu SRS sau mốc inference bị từ chối.

## Dữ liệu, so sánh và chống leakage

Run mặc định dùng 1.024 train, 256 validation và 512 test, K=300. Mỗi seed
định danh toàn bộ trajectory và lịch sử; các namespace lần lượt bắt đầu ở
1.000.000, 2.000.000, 3.000.000, không giao nhau. Chọn checkpoint bằng
validation NMSE, kể cả trạng thái khởi tạo; test chỉ được chấm sau lựa chọn.
Không thay kiến trúc/hyperparameter sau khi nhìn test run đầu.

Simulator là đáp ứng đa đường giải tích với sum-of-sinusoids, các bảng delay/
gain EPA/EVA/ETU và Doppler 0/5/30/70/100/300 Hz. Thời gian symbol được xấp xỉ
đều trong subframe. Có comb, vùng chồng lấn khác nhau, tuổi thay đổi và mất
event; KHÔNG xác nhận lịch RRC hợp lệ cho các event sinh ra. Không chạy
SC-FDMA/waveform, ICI/ISI, UL-SCH hoặc giải mã. Doppler là oracle cung cấp;
noise metadata có sai số lognormal với sigma_log=0.2. Do đó đây là feasibility
test, không phải kết quả độ chính xác LTE triển khai.

Model v2 nhận cùng DMRS và SRS gần nhất còn quan sát được, nội suy tuyến tính
trên các RE đã đo và nearest tại biên. Chỉ adapter baseline mới tính feature
SNR mà v2 bắt buộc nhận, từ noise tham chiếu công suất kênh kỳ vọng bằng 1.
V3 nhận lịch sử tối đa bốn event; đây là khác biệt thông tin có chủ đích,
không phải ablation chỉ đổi SNR thành noise/power.

HDF5 cũ chỉ có SRS nội suy, thiếu raw mask/history. Importer v3 tắt nhánh SRS;
baseline v2 giữ input nguyên bản. Có thêm `best_student_no_srs`, `v3_no_srs`
và `v3_latest_only` để thấy ảnh hưởng của việc bỏ bớt input. Đây là ablation
inference, chưa phải các model được train riêng trong cùng điều kiện.

Ngoài 128 mẫu test cũ, final run chấm 64 mẫu từ shard đầu của mỗi scenario
trong `matlab/data/lte_benchmark/`: 15 scenario, tổng 960 mẫu. Kết quả lưu
riêng từng scenario; không gộp thành kết luận model mới hơn/kém trên raw SRS.
Các mẫu này là waveform pilot-only từ generator cũ, chưa phải payload BLER.
Lineage huấn luyện checkpoint cũ vẫn là `declared_unverified`.

Metric là mean per-sample complex NMSE trên toàn grid K×14, rồi lấy
`10*log10(mean NMSE)`, không phải trung bình NMSE dB và không phải BLER.
CI bootstrap 1.000 lần dùng chênh lệch NMSE theo cặp, gom các mẫu cùng seed
thành một trajectory cluster. Report giữ số cluster; không tạo CI khi chỉ
có một seed. Việc bỏ SRS làm khác input của benchmark HDF5 được ghi rõ.

## Kết quả đã đo

Run cuối dùng cùng kiến trúc/hyperparameter/seed như run đầu; lần chạy lại
phục vụ kiểm tra bổ sung và xác minh bản sửa padding, không chọn cấu hình
dựa trên test. Best checkpoint ở epoch 19 (đếm từ 1).

NMSE dB dưới đây càng âm càng tốt:

| Tập đánh giá | N | LS | best_student.onnx | V3 warm start | V3 sau train |
|---|---:|---:|---:|---:|---:|
| Mô phỏng SRS thưa, trajectory độc lập | 512 | -3.1144 | -14.4358 | -11.3128 | -14.2715 |
| Test HDF5 cũ, V3 không có raw SRS | 128 | -1.7218 | -14.0007 | -11.1271 | -13.3521 |
| 15 scenario HDF5 ngoài, V3 không có raw SRS | 960 | -2.9277 | -14.8882 | -11.2178 | -14.0610 |

Trên mô phỏng, V3 kém model cũ 0.1643 dB; chênh lệch mean NMSE theo cặp
V3−v2 là +0.00138846, bootstrap CI 95% [+0.00049391, +0.00222105]. CI này
chỉ phản ánh test trajectories cố định, không bao gồm độ bất định do seed
huấn luyện hay sai khác simulator.

Khi tắt SRS ở cả hai model, aggregate 960 mẫu ngoài lần lượt là -14.0613 dB
(v2) và -14.0610 dB (v3): gần bằng nhau về point estimate. Việc giữ SRS nội
suy cho baseline giúp v2 đạt -14.8882 dB. Không diễn giải phép so sánh thiếu
raw history này thành đánh giá đầy đủ lợi ích lịch sử SRS.

Trên mô phỏng, V3 dùng toàn lịch sử đạt -14.2715 dB, chỉ giữ event gần nhất
đạt -14.2611 dB và không SRS đạt -14.1916 dB. Đây là ablation của cùng weights,
chưa đủ căn cứ để chốt lợi ích của bốn event so với chi phí lưu/xử lý chúng.

Latency session.run p50, microsecond, một thread CPU:

| K | best_student.onnx | V3 |
|---:|---:|---:|
| 72 | 164.55 | 291.80 |
| 144 | 204.40 | 395.40 |
| 300 | 337.90 | 626.90 |
| 600 | 521.45 | 963.55 |
| 1200 | 940.85 | 1717.20 |

V3 chậm khoảng 1.8–1.9 lần ở phần lớn kích thước trong run này; p95 có
dao động lớn hơn, xem JSON. Chưa tối ưu pooling/graph hoặc fold BN của V3.
Không suy ra deadline toàn bộ receiver từ session timing.

23/23 tests qua; compileall và git diff whitespace check qua. Max absolute
PyTorch/ONNX drift trên primary test là 9.54e-7, trên 128 mẫu HDF5 là 1.19e-6,
nhỏ hơn 1e-5. Đã kiểm tra thêm padding J=1/J=4 trên chính checkpoint/ONNX
đã train, cùng các fingerprint/source hashes. Không có formatter/linter/type
checker cấu hình sẵn trong repo và không cài dependency mới để chạy chúng.

## Các ca kiểm thử tường minh

Chạy bằng `unittest`, không thêm dependency kiểm thử.

| Ca | Dữ liệu / hành động | Kỳ vọng |
|---|---|---|
| Comb/partial overlap | RE 98:2:112, allocation 100…111 | Chỉ local 0/2/4/6/8/10 có mask=1, giá trị đúng |
| Hopping | Hai event ở 100/102 và 108/110 | Mỗi event giữ đúng tần số vật lý |
| Không giao / kênh zero | RE ngoài allocation; RE đo được bằng 0 | Mask lần lượt 0 và 1 |
| Index lỗi | Duplicate hoặc fractional subcarrier | ValueError |
| Complex noise | I/Q variance mỗi nhánh 0.01 | Mean complex noise power gần 0.02 |
| Chuẩn hóa | H=3+4j, noise=1 | RMS=5; noise'=1/25; power'=(25−1)/25 |
| SRS dùng chung scale | H_SRS=6+8j, noise=2 | Noise'=2/25; power'=(100−2)/25 |
| Zero input | Kênh/noise/mask bằng 0 | Scale dương, input/output hữu hạn |
| Input không hợp lệ | Age/noise âm, NaN, float64, mask=0.5, sai shape | Từ chối trước inference |
| Replay | Lặp cùng trajectory seed | Cả input và target khớp tuyệt đối |
| Split leakage | Trùng bất kỳ cặp train/val/test | Từ chối trước optimizer |
| Raw archive | Pack/load NPZ, đổi nhãn split | Roundtrip đúng; split sai bị chặn |
| Model mới | Head zero | Khớp baseline tính độc lập bằng NumPy |
| Padding | Thay giá trị tại mask=0 | Pooling không thay đổi |
| Độ dài padding | Một event thật, thêm ba event rỗng | Tất cả pooled features không thay đổi |
| Permutation | Đảo thứ tự lịch sử, head nonzero | Output không thay đổi trong sai số số học |
| Age/noise | Một observation cũ 100 ms hoặc noise=100 | Đóng góp giảm so với quan sát mới/sạch |
| Không SRS | Backprop và optimizer step thật | Gradient hữu hạn; head được cập nhật |
| Warm start | Nạp model cũ vào v3 | Model cũ không bị sửa; cột noise/power mới bằng 0 |
| Checkpoint | Save/load strict; đưa checkpoint v2 vào loader | Output khớp; contract sai bị từ chối |
| ONNX động | B=3, R=2, J=1, K=72/144/300/600/1200 | Khớp PyTorch với atol/rtol 1e-5 |
| ONNX contract | Gọi runtime v3 với model v2 | Fingerprint mismatch |
| Baseline regression | ONNX cũ và checkpoint gốc, năm giá trị K | Output khớp trong 1e-5 |
| HDF5 adapter | Load test v2 | Không bịa SRS; đúng shape/normalization |

Một số hàng tương ứng subcase trong cùng test method. Tổng lần chạy cuối
phải đọc từ test log; số method hiện tại là 23. Các test tích hợp cần model
và HDF5 cục bộ đã có. Exporter TorchScript phát deprecation warning từ
PyTorch; giữ cùng exporter/opset 17 với repo để hạn chế thay đổi runtime.

## Chạy lại và dùng dữ liệu thật

Từ root project trong PowerShell:

```powershell
$env:PYTHONPATH = 'src'
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m compileall -q src/estimation/srs_history.py src/estimation/history_channel_model.py src/estimation/experiment_srs_history.py src/data/srs_history_data.py tests/test_srs_history.py
.venv/Scripts/python.exe src/estimation/experiment_srs_history.py --output-dir artifacts/results/dmrs_srs_v3/replay --benchmark-root matlab/data/lte_benchmark
```

CLI từ chối ghi đè report đã có. Checkpoint mới được load bằng
`estimation.history_channel_model.load_history_checkpoint()`, không dùng
loader v2. Dùng `run_history()` để kiểm tra tensor và fingerprint trước
ONNX inference. File hash được ghi trong report; đây chưa phải adapter
production có cơ chế xác minh model artifact độc lập.

Để train dữ liệu thật, cấp đủ ba file `--raw-train`, `--raw-val`, `--raw-test`.
Archive NPZ dùng `allow_pickle=False`, mỗi file một K, các trường:

```text
split, contract_fingerprint          # scalar string
h_dmrs                              # complex [N,1,2,K], physical units
noise_dmrs                          # broadcastable to [N,1,2,K]
h_srs                               # complex [N,1,J,K], actual observations
srs_mask, srs_age_ms, noise_srs      # broadcastable to [N,1,J,K]
doppler_hz                          # [N,1]
target                              # complex [N,1,K,14], chỉ dùng loss/scoring
trajectory_id                       # integer [N], globally consistent across files
legacy_reference_noise              # positive [N], chỉ cho adapter baseline v2
```

`legacy_reference_noise` theo cùng unit-expected-channel-power convention
của generator v2; không dùng variance sau RMS làm trường này. Kiểm tra
timestamp/port/gain/measurement lineage trước khi pack. Input không chứa
SNR feature. Loader hiện nạp split vào RAM để giảm I/O; dữ liệu lớn cần
sharding/streaming theo pattern HDF5 hiện có trước khi chạy full training.
Checkpoint lưu optimizer/RNG/provenance nhưng CLI chưa hỗ trợ resume;
không tuyên bố resume chính xác chỉ từ file này.

## Độ phức tạp mô hình

Đối chiếu trực tiếp `best_student.pt` và checkpoint V3 đã train T4, ở
`eval()`/`inference_mode()`. Ký hiệu B là batch, R là số Rx xử lý độc lập,
K là số subcarrier PUSCH, J là số slot SRS history, C=16 hidden channels,
D=3 residual blocks, L=14 symbol đầu ra. Tham số dùng chung giữa các Rx;
tăng B/R không làm tăng số trọng số.

### Số tham số và dung lượng trọng số

| Thành phần | Student cũ | V3 | Giải thích |
|---|---:|---:|---|
| Stem 1×1 | 128 | 192 | Input tăng từ 7 lên 11 feature, output C=16 |
| Ba residual blocks | 3.744 | 3.744 | Mỗi block 1.248, gồm depthwise, BatchNorm, expand/project |
| FiLM Linear | 384 | 480 | Context tăng từ 3 lên 4, output 2DC=96 |
| Head 1×1 | 924 | 924 | 2C=32 → 2L=28, có bias |
| **Tổng tham số** | **5.180** | **5.340** | **Tăng 160, tương đương 3,09%** |

Các số trên tính cả bias và affine parameters của BatchNorm, không tính
running statistics/buffer. Trọng số FP32 chiếm 20.720 byte ở student cũ và
21.360 byte ở V3 (20,86 KiB). Mỗi model còn 464 byte buffer trong PyTorch.
Đây là dung lượng tensor, khác kích thước ONNX/checkpoint có graph, metadata,
optimizer và serialization overhead. V3 T4 xuất ONNX 48.576 byte.

### MACs và FLOPs cho một lần forward

Quy ước 1 MAC là một phép nhân–cộng; quy đổi **1 MAC ≈ 2 FLOPs**. Chỉ đếm
Conv2d và Linear, theo dense kernel có padding, kể cả phép nhân với padding
zero. Không trừ phép toán do mask SRS=0. Dilation 1/2/4 giữ kích thước output
và số phần tử kernel, nên không đổi nominal MACs của cùng một block.

Với một sample, một Rx, chi phí Conv/Linear của V3 là:

```text
Stem, F=11:         2K × F × C                          = 352K MAC
D residual blocks: D × 2K × (9C + 2C² + 2C²)            = 7008K MAC
Head:              K × (2C) × (2L)                     = 896K MAC
FiLM:              4 × (2DC)                           = 384 MAC

V3:                MAC = 8256K + 384
Student cũ:        MAC = 8128K + 288
Batch/Rx:          nhân các công thức trên với B × R
```

| K | Student cũ, MMAC | V3, MMAC | V3, MFLOPs ≈ 2×MMAC |
|---:|---:|---:|---:|
| 72 | 0,585504 | 0,594816 | 1,189632 |
| 144 | 1,170720 | 1,189248 | 2,378496 |
| 300 | 2,438688 | 2,477184 | 4,954368 |
| 600 | 4,877088 | 4,953984 | 9,907968 |
| 1200 | 9,753888 | 9,907584 | 19,815168 |

Tại K=300, nominal MACs tăng **1,58%**. Bảng này **không phải tổng FLOPs
toàn forward**: chưa tính bias additions, BatchNorm/ReLU, residual/FiLM
elementwise, LS interpolation, log1p/exp, reductions/divisions của SRS pooling,
input validation, dựng feature, copy hoặc truyền CPU/GPU. Runtime có thể
fuse/thay đổi graph nên nominal MACs cũng không phải phép đếm instruction.

SRS pooling xử lý dense `[BR,J,6,K]`, có độ phức tạp O(BRJK), dù nhiều RE
có mask=0. Nó không có tham số học được; tăng J không tăng số tham số hoặc
MACs backbone sau pooling, nhưng tăng chi phí pooling và bộ nhớ đầu vào.
Tổng chi phí tính toán theo cấu trúc hiện tại có dạng:

```text
O(BR × [KFC + DK(C² + 9C) + KCL + DC + JK])
```

Khi C/D/L/F cố định như checkpoint hiện tại, chi phí tăng tuyến tính theo
K và theo J ở riêng nhánh pooling, không có attention bậc hai theo J.
MACs gần nhau không đảm bảo latency gần nhau: run CPU trước tại K=300 đo
p50 337,90 µs (v2) và 626,90 µs (V3). Chưa có profiling theo operator để
kết luận phần nào chi phối chênh lệch thời gian đó.

### Bộ nhớ tensor và chi phí huấn luyện

Input FP32 của V3 chiếm `4 × [BRK(8 + 6J) + B]` byte; số hạng B là Doppler.
Output chiếm `4 × BR × 2KL = 112BRK` byte. Bảng dưới dùng B=R=1, J=4,
1 KiB = 1.024 byte; chưa tính scale để hoàn nguyên biên độ:

| K | Input student cũ, KiB | Input V3, KiB | Output mỗi model, KiB |
|---:|---:|---:|---:|
| 72 | 3,94 | 9,00 | 7,88 |
| 144 | 7,88 | 18,00 | 15,75 |
| 300 | 16,41 | 37,50 | 32,81 |
| 600 | 32,81 | 75,00 | 65,63 |
| 1200 | 65,63 | 150,00 | 131,25 |

Với J=4, input tăng khoảng **2,29 lần**. Đây là tensor tại ranh giới model,
không phải peak RAM/VRAM. Các bản view/expand không luôn cấp phát thêm,
nhưng concatenation, pooling và conv có intermediate/workspace riêng.
Bộ nhớ suy luận có dạng O(P + BRK[J+C+L]); khi train, autograd giữ thêm
activation qua các block, có dạng O(P + BRK[J+DC+L]), với P là số tham số.

Ở FP32 AdamW, riêng weights + gradients + hai moment tensors cần xấp xỉ
16P = 85.440 byte cho V3, chưa gồm buffer, bản best-state, optimizer counters,
activation, targets hoặc CUDA workspace. Không dùng con số này để dự đoán
peak VRAM. Run T4 thực tế đo peak allocated CUDA memory **125,58 MiB**.

Với batch=64, R=1, K=300, một training forward dùng **158,54 MMAC** cho
Conv/Linear. Run 4.096 mẫu × 40 epoch có 2.560 optimizer steps, tương ứng
**405,86 GMAC chỉ cho các training forward**. Validation, backward, optimizer
và các phép toán ngoài Conv/Linear chưa nằm trong số này. Không quy chi phí
backward thành một hệ số chính xác vì có hai epoch freeze backbone và còn
gradient qua input của block. Thời gian train T4 đo được là 33,33 giây;
đây là số đo của cấu hình cụ thể, không phải cam kết cho batch/K/J khác.

### Cách kiểm chứng số liệu

Đã đếm `parameters()`/`buffers()` của checkpoint, gắn forward hooks cho
mọi Conv2d/Linear và thực thi ở K=72/144/300/600/1200. Kết quả khớp hai
công thức MACs ở trên tại cả năm kích thước. Kiểm tra chéo độc lập bằng
`torch.profiler` CPU với `with_flops=True`, chỉ lấy Conv/Linear ở K=300:
Conv2d = 4.953.600 FLOPs, Linear = 768 FLOPs, tổng **4.954.368 FLOPs**,
đúng bằng 2 × 2.477.184 MACs. Không chạy lại huấn luyện để lập phần này.

## Chi phí CPU và quyết định sau smoke test

Student cũ có 5.180 parameters; v3 có 5.340 (+3,09%). Với J=4, input FP32
trên một Rx tăng từ 14K lên 32K số thực, chưa tính scale/Doppler. Ít parameters
hơn hoặc gần bằng không đảm bảo latency tương đương; xem timing thực trong
report, chỉ đo `session.run`, batch=1, một CPU thread, warmup=10/runs=60,
không gồm dựng feature, validate, truyền dữ liệu và receiver phía sau.

Ngân sách mặc định: tối đa 20 epoch, batch 32, AdamW 3e-4, patience 5,
gradient clip 1, history dropout 20%, tối đa 180 giây train kiểm tra sau
mỗi epoch. Toàn bộ train chạy CPU hai thread, không dùng dịch vụ GPU trả phí.
Tổng tensor resident được report riêng; không phải phép đo peak RAM.

Run cuối: 640 optimizer steps, train + validation trong vòng lặp mất
39.84 giây; toàn script gồm generation/export/15 scenario/timing mất
62.35 giây. Tổng ba lần train trong phiên này là 116.63 giây CPU wall time.
Tensor input/target/legacy cache của ba split chiếm 159.136.768 byte
(khoảng 151.76 MiB), chưa gồm activations/optimizer/runtime. ONNX V3 dài
48.576 byte; không dùng kích thước file để suy ra peak RAM hoặc latency.

Để dự toán run lớn trên CÙNG CPU/K/batch, có thể lấy thời gian optimizer
step đo được nhân `ceil(N_train/batch)*epochs`, cộng validation/generation.
Đây chỉ là ngoại suy: I/O, K/J, hardware và batch khác có thể đổi throughput.
Chưa đo GPU VRAM, chi phí cloud, điện năng hoặc thời gian sinh waveform.

Model mới chưa vượt baseline trong run đầu. Không thay model triển khai.
Bước tiếp theo có giá trị là thu raw SRS history đúng UE/port/timestamp,
train/validate độc lập trên waveform phù hợp rồi kiểm tra NMSE, BLER và
latency. Để kết luận riêng tác dụng noise/power, cần retrain các ablation
với cùng kiến trúc, dữ liệu, seed và ngân sách; inference dropout hiện tại
không đủ để kết luận nhân quả.

## Chạy thực tế trên Colab T4 — 18/10/2026

Notebook đã tạo và chạy:
[DMRS_SRS_V3_T4.ipynb](https://colab.research.google.com/drive/16Z1v3aQBUW2ui81yNYxCSYFd9U8jeEYQ).
Đầu ra xác nhận `CUDA available: True`, `GPU: Tesla T4`. Script có thêm
`--device cpu|cuda` (mặc định CPU), từ chối fallback nếu yêu cầu CUDA nhưng
không có GPU. Batch/target được chuyển đúng device; export và đánh giá ONNX
quay về CPU. Không đổi kiến trúc, feature contract hay precision FP32.

Chạy 4.096 train / 512 validation / 512 test, K=300, batch=64, 40 epoch,
patience=8, giới hạn train 600 giây. Best checkpoint chọn bằng validation
ở epoch 39. Thời gian train 33,33 giây, toàn script 46,22 giây; PyTorch
peak allocated CUDA memory 125,58 MiB, chưa tính toàn bộ CUDA context/runtime.

| Model / ablation | NMSE dB trên cùng 512 test trajectories |
|---|---:|
| best_student.onnx | -14.4358 |
| V3 warm start | -11.3128 |
| V3 train T4 | **-14.6226** |
| V3 train T4, tắt SRS lúc inference | -14.5782 |
| V3 train T4, chỉ giữ SRS gần nhất | -14.6235 |

V3 cải thiện point estimate 0,1868 dB so với baseline. Đã tăng dữ liệu train
và số epoch so với run CPU; không quy cải thiện chất lượng cho GPU. Lợi ích
bốn event chưa được chứng minh: latest-only vẫn nhỉnh hơn rất nhỏ trong run
này. CI 95% cho chênh lệch linear NMSE V3−v2 là [-0,00239869; -0,00077508],
chỉ theo test trajectories, chưa xét bất định do seed huấn luyện.

Trên Colab: 24 test methods, 23 qua (bao gồm optimizer step CUDA thực), một
test bỏ qua vì không upload HDF5 cũ. PyTorch/ONNX drift 1,07e-6 < 1e-5.
Trên máy local: 23 qua, test CUDA bỏ qua vì CPU-only; CLI CPU smoke mới qua.

Gói nguồn/checkpoint upload chỉ 176.773 byte, có SHA-256 từng file. ZIP kết
quả 128.521 byte gồm checkpoint, ONNX, full report, per-sample errors và log;
đã nhúng vào đầu ra Cell 5 dưới dạng liên kết data URI để lưu cùng notebook.
Tải qua browser không trả file local; sau đó đã dùng Google Drive connector
lấy notebook đầy đủ, giải mã ZIP, kiểm tra SHA-256 và khôi phục artifact vào
`artifacts/results/dmrs_srs_v3/t4_20261018/`. Checkpoint nạp lại trên CPU, ONNX
qua checker, source hashes khớp; tám mẫu test đầu được replay và khớp lỗi đã
lưu ở Colab. Max absolute PyTorch/ONNX drift khi replay local là 7,15e-7.
Thống kê được lưu tại
[`experiments/dmrs_srs_v3_t4_summary.json`](experiments/dmrs_srs_v3_t4_summary.json).
Full report nằm tại
[`experiments/dmrs_srs_v3_t4_metrics.json`](experiments/dmrs_srs_v3_t4_metrics.json),
notebook chạy lại (chỉ code, không nhúng trọng số vào Git) ở
`notebooks/dmrs_srs_v3_t4_colab.ipynb`. Bản notebook đầy đủ đầu ra được giữ ở
`artifacts/results/dmrs_srs_v3/t4_20261018/DMRS_SRS_V3_T4_executed.ipynb`;
ảnh xác nhận từ giao diện Colab là `colab_t4_proof.jpg` trong cùng thư mục.
Notebook hiển thị all changes saved sau khi hoàn thành.

Lệnh tương đương từ root project trên Colab:

```bash
python src/estimation/experiment_srs_history.py --device cuda --train-samples 4096 --val-samples 512 --test-samples 512 --epochs 40 --patience 8 --batch-size 64 --max-train-seconds 600 --output-dir artifacts/results/dmrs_srs_v3/t4_20261018
```

Nếu tạo lại bundle, cập nhật hash trong bootstrap; không dùng ZIP chứa script
CPU cũ rồi chỉ chọn GPU ở giao diện. Kết quả T4 vẫn là kiểm thử surrogate,
không thay quyết định cần raw SRS history/waveform/BLER trước triển khai.

## Tài liệu áp dụng

- [Claude Code best practices](https://code.claude.com/docs/en/best-practices):
  đọc trước, đặt check thực thi được, giữ checkpoint và sửa theo bằng chứng.
  Đây là hướng dẫn quy trình coding, không phải bằng chứng kiến trúc AI tối ưu.
- [PyTorch saving/loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html):
  state_dict, eval/inference mode và lưu optimizer khi cần tiếp tục huấn luyện.
- [`mlops_feature_architecture.md`](mlops_feature_architecture.md): contract mới
  khi đổi semantics, fingerprint và adapter tường minh.
- [`ai_model_reference.md`](ai_model_reference.md),
  [`pusch_finetune_architecture.md`](pusch_finetune_architecture.md): normalization,
  warm start, output scale và baseline compact hiện tại.
- [`test_dataset_design.md`](test_dataset_design.md),
  [`pusch_prompt_revised.md`](pusch_prompt_revised.md),
  [`pusch_validation_report.md`](pusch_validation_report.md): seed lineage,
  paired comparison, phân biệt feasibility/waveform/BLER và giới hạn CI.
