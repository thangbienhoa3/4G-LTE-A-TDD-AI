# Fine-tune backbone best cho SRS tùy chọn

> Tài liệu chuyên sâu về teacher optional-SRS; số liệu thuộc các lượt ngày 19/10/2026. Để chạy model hiện có, xem [hướng dẫn chạy](huong_dan_chay.md).

Ngày 19/10/2026, nhánh `codex/best-optional-srs-finetune`.

## Kết quả được chọn: T4 FP32

| Chế độ | Teacher optional-SRS FP32, NMSE dB |
| --- | ---: |
| Có SRS | -15,3435 |
| Thiếu SRS | -14,9359 |

Các giá trị được đo trên cùng 1.200 row test 25 PRB đã audit.

| Lượt T4 | Epoch thực chạy | Best validation | Train giây |
|---|---:|---:|---:|
| AMP | 80 | 0,0323944986 | 127,037 |
| AMP + noise/phase, tiếp tục | 12 | 0,0323944986, giữ checkpoint đầu vào | 21,054 |
| **FP32** | **80** | **0,0323943794** | **109,706** |

Chọn FP32 bằng validation. Chênh validation với AMP chỉ `1,19e-7`, không
diễn giải là ưu thế accuracy đáng kể. Best epoch FP32 là 79 (one-based).
FP32 giảm **13,64% training time** so với lượt AMP full cùng cấu hình.
Peak CUDA allocated FP32 **212,31 MiB**, AMP **140,53 MiB**; đây không phải
tổng CUDA context/reserved memory. Tổng ba lượt là **257,796 giây train**,
không gồm chuẩn bị, chuyển data, kiểm thử, export/evaluate và microbenchmark.

Artifact chọn: `artifacts/models/best_optional_srs.pt` và
`artifacts/models/best_optional_srs.onnx`. ONNX SHA256:
`7ea36448e173c0971ae2c9efe69ee46fa6789fcfc0ef566367b9106c100d0a20`.
Chi tiết từng lượt ở `docs/experiments/best_optional_srs_selection.json`,
report đầy đủ ở `best_optional_srs_selected_report.json`.
`best_optional_srs_errors.npz` giữ per-row errors và seed IDs (seed IDs được
bổ sung từ đúng shard test local đã xác minh hash) để replay bootstrap.
Ảnh xác nhận Colab: `experiments/best_optional_srs_colab.png`.

## Model và hợp đồng hiện tại

`BestOptionalSRS` dùng 32 channels, bốn residual blocks GroupNorm/SiLU,
FiLM và head dự đoán correction trên baseline DMRS. Model có **21.756 tham số**.
Checkpoint bàn giao là `best_optional_srs.pt`, ONNX là `best_optional_srs.onnx`.

Contract giữ nguyên:

```text
dmrs    float32 [B,R,4,2,K]
srs     float32 [B,R,5,K]
doppler float32 [B,1] Hz
output  float32 [B,R,2,K,14]
```

Mask 0 gate mọi feature SRS; không cần age/history. Hai DMRS ở symbol 3/10
zero-based luôn còn nguyên khi che SRS. Giữ scale chung noisy-DMRS RMS và
noise variance tổng phức. Checkpoint mới dùng loader `load_best_optional`;
dùng đúng loader cho kiến trúc này khi khôi phục model.

## Dữ liệu và chống leakage

Dùng lại năm shard waveform 25 PRB trong `PUSCH/pusch_payload_full`:
5.600 train / 1.200 validation / 1.200 test, tương ứng 700/150/150 seed.
Đọc một lần vào RAM, kiểm tra source/config/split, comb thực đo, duplicate
`(seed_id,sample_in_seed)` và seed overlap trước optimizer step đầu tiên.
SHA256 theo `docs/experiments/dmrs_srs_v3_waveform_data.json` đã đối chiếu
local và Colab. Chỉ chọn RE comb thực đo; không xem điểm nội suy là phép đo.

Đã tìm `4G-LTE-A-AI/data`: có train/val/test và `siso_h5_offset1000`.
Lượt này ưu tiên waveform đã audit, không ghép tùy tiện shard cũ thiếu
lineage/comb metadata vào adapter. Chưa train các allocation 6/15/50/75/100
PRB; kiểm tra dynamic shape ONNX không phải bằng chứng accuracy ở các PRB đó.

Tập test 25 PRB đã được xem ở các lượt V3 trước; không phải blind holdout.
Missing-SRS được mô phỏng bằng che mask, chưa có capture mất SRS thực tế.
Noise/Doppler là oracle từ simulator, không phải estimate receiver thực.

## Lịch fine-tune và lựa chọn

Lượt đầu: seed 20261019, batch 64, AdamW LR 1e-4, weight decay 1e-4,
cosine xuống 5% LR, freeze blocks hai epoch đầu, clip gradient 1,
80 epoch tối đa, patience 12, budget 600 giây kiểm tra ở cuối epoch.
Che SRS độc lập với xác suất 75% mỗi sample/batch. Chọn checkpoint bằng:

```text
validation = 0.25 * mean_truth_NMSE_with_SRS
           + 0.75 * mean_truth_NMSE_without_SRS
```

Đây là ưu tiên công khai cho missing-SRS, không phải metric balanced.
Mỗi metric là dB của trung bình NMSE từng sample; không lấy trung bình dB.
So best gốc trên đúng cùng target, cùng scale, cùng chế độ SRS. Best gốc
được zero cả SRS Re/Im và age_norm khi thiếu SRS. CI bootstrap theo 150
seed độc lập, giữ tám row trong một seed như một cluster.

Lượt thứ hai: tiếp tục checkpoint đã chọn, LR 3e-5, không freeze, tối đa
40 epoch/300 giây, thêm phase và noise augmentation. Không có cải thiện
validation sau 12 epoch, dừng sớm và khôi phục nguyên checkpoint đầu vào.
Không gọi đây là cải thiện do augmentation. Lượt đối chứng FP32 dùng cùng
initialization/data/seed/lịch LR với lượt AMP, chọn giữa các lượt bằng
validation, không chọn bằng test. Mọi lượt đều được giữ lại trong evidence.

## Random SNR/Doppler hợp lý

Không random lại Doppler metadata của waveform có sẵn: Doppler phải khớp
diễn tiến thời gian của channel truth và các observation. Simulator Python
hiện có `synthetic_split` random Doppler rồi sinh cả quỹ đạo sum-of-sinusoids
theo Doppler đó; SNR uniform từ -5 đến 30 dB đi kèm AWGN. Đây chỉ là analytic
surrogate, không tự động thay được waveform MATLAB/BLER.

Augmentation waveform random một mức suy giảm `delta ~ Uniform(0,3)` dB:

```text
extra_total_complex_variance = stored_variance * (10**(delta/10) - 1)
noise_I, noise_Q ~ Normal(0, extra_total_complex_variance / 2)
```

Cộng noise độc lập lên DMRS và RE SRS có mask 1; không cố khử noise cũ để
tạo SNR cao giả. Mức SNR có thể thấp hơn miền gốc tối đa 3 dB. Sau đó cập
nhật variance, RMS input-only, power estimate và scale target đồng bộ.
Xoay một pha chung cho LS/SRS/target của mỗi sample. Target không tham gia
tạo feature. Doppler giữ nguyên. Teacher cache bị từ chối khi augmentation
đổi observation, tránh dùng teacher target không còn khớp input.

## Tốc độ và chi phí

Đã thử AMP autocast FP16 + GradScaler, giữ loss/reduction FP32 theo
[hướng dẫn PyTorch](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).
Không mặc định AMP nhanh hơn: benchmark T4, B=64, K=300, batch resident,
bốn round đổi thứ tự FP32/AMP, mỗi round warm-up 5 và đo 20 optimizer steps:

| Precision | Median steps/s |
|---|---:|
| FP32 | 95,8438 |
| AMP | 87,0291 |

AMP đạt 0,908 lần throughput FP32 trong phép đo này. Benchmark gồm forward,
backward, AdamW, gradient clipping và input validation; không gồm load shard,
validation scoring, export hoặc download. Không suy rộng sang mạng lớn/GPU khác.

Đọc shard một lần, dùng data cache local của runtime, early stopping, LR thấp
và không chạy teacher mỗi batch giảm công việc thừa. Không bật torch.compile
cho lượt ngắn khi chưa có đo hoàn vốn compile. Chưa đo tiền Colab hay điện năng;
thời gian training chỉ là đại lượng compute đã đo, không phải hóa đơn.

Lượt CPU kiểm tra trong lúc xử lý mount Drive: 6 epoch, 205,953 giây train,
224,564 giây toàn script. Vượt cap 180 giây vì kiểm tra cuối epoch. CPU này
không phải lượt được chọn và không cộng vào GPU training time.

## Kiểm chứng và artifact

Local suite: 40 ca, 39 pass, một CUDA skip. Colab: 40 ca, 39 pass gồm CUDA,
một fixture historical không có nên skip. Đã kiểm tra backbone transfer,
mask invariance, missing-SRS gradient, batch independence, checkpoint strict
round-trip và augmentation không mutate/input không phụ thuộc target.

Replay local đủ 1.200 test rows của model T4 AMP khớp per-row NMSE Colab với
max drift `8,94e-8`. Dynamic B=2/R=2/K=72,300,600,1200, cả có/không SRS:
PyTorch–ONNX max drift `1,43e-6`, dưới ngưỡng `1e-5`. Đây là parity, không
phải phép đánh giá accuracy đa bandwidth hoặc nhiều Rx thực tế.

Model **FP32 được chọn** cũng đã replay đủ 1.200 rows: per-row NMSE max
drift `5,96e-8`; dynamic B=2/R=2/K=72,300,600,1200 cả hai chế độ SRS có
PyTorch–ONNX max drift `1,1921e-6`. Colab export parity FP32 `8,3447e-7`.

Notebook `notebooks/best_optional_srs_colab.ipynb` ghi lại quy trình tạo teacher
trước đây. Sau khi loại checkpoint khởi tạo cũ, không chạy lại notebook đó
như một quy trình được hỗ trợ. Dùng teacher đã bàn giao và notebook
`notebooks/optional_srs_student_colab.ipynb` để distill student hiện tại.
Tạo bundle bằng `python src/estimation/build_best_colab_bundle.py --distillation`;
bundle không chứa shard dữ liệu.

Các báo cáo trong `docs/experiments/` ghi nhận kết quả lịch sử. Artifact
PT/ONNX hiện tại nằm trong `artifacts/models/`; ZIP snapshot cũ không nằm
trong bộ bàn giao.
