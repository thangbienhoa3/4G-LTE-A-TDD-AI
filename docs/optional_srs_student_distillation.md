# Chắt lọc best_optional_srs trên Colab

> Dành cho optional-SRS student mới. Người mới đọc [huấn luyện](huan_luyen.md) trước; số liệu trong tài liệu thuộc các lượt ghi ngày bên dưới.

> Các bộ test Python nhắc tới bên dưới không có trong Git hiện tại; số pass là
> ghi nhận lịch sử. Cần nhận/khôi phục suite trước khi chạy lại.

Luồng triển khai CPU đã tích hợp static + AVX2 + I/O binding: xem
[luồng CPU chính](student_fast_cpu.md) để build và sử dụng mặc định.

## Trạng thái đã kiểm chứng ngày 20–21/10/2026

Lượt 20/10 đã train 10 ứng viên trên Tesla T4, tổng **2.163,948 giây train**.
Chuỗi tạo ứng viên được chọn gồm hai lượt 32-kênh, tổng **483,004 giây**;
không cần lặp lại các sweep thất bại khi replay chuỗi này. Teacher cache của
các lượt tìm kiếm tốn tổng 8,224 giây, FP32 resident để tránh forward teacher
và copy PCIe trong từng batch. Benchmark selected student đạt FP32 126,70
step/s, AMP 103,07 step/s trên T4: AMP chỉ bằng 0,8135 lần throughput FP32.
Đây là step attempts trên batch resident, không phải giá Colab hoặc điện năng.

Ứng viên lưu tại `artifacts/models/best_optional_student.pt/.onnx` là flat 32x4:
20.092 tham số so với teacher 21.756 (**giảm 7,65%**). Forward hooks đo
Conv/Linear MAC ở B=R=1, K=300: 5.434.624 so với 11.252.224. Việc gộp pilot
giảm khối lượng tính nhiều hơn mức giảm tham số; không suy latency từ MAC.

| Test 25 PRB, cùng 1.200 row | Teacher NMSE dB | Student NMSE dB | Thay đổi NMSE tuyến tính |
|---|---:|---:|---:|
| Có SRS | -15,3435 | -15,6269 | -6,317% |
| Thiếu SRS | -14,9359 | -15,0280 | -2,099% |
| Trộn 50/50 | -15,1177 | -15,2850 | -3,779% |

CI 95% theo 150 seed cho thay đổi NMSE lần lượt [-7,956%; -4,655%],
[-3,610%; -0,666%], [-5,247%; -2,306%]. Cả ba tiêu chí trung bình toàn chế độ
đạt. CPU local, 2.000 lần đo/case: speedup p50 **2,346–2,354x**, p95
**2,140–2,186x** so với `best_optional_srs.onnx`, cùng FP32/CPU/1 thread.
PyTorch–ONNX drift tối đa 1,55e-6; NMSE từng row replay Colab/local lệch tối đa
5,96e-8.

**Chưa đạt ngưỡng 1% trên mọi stress cohort.** Khi thiếu SRS, SNR<0 dB tăng
4,504% (50 row/33 seed, CI [1,231%; 7,737%]); Doppler>=200 Hz tăng 1,552%
(192 row/24 seed, CI [-0,277%; 3,218%]). Validation cũng phát hiện low-SNR
missing-SRS tăng 2,511%. Vì vậy `PASS` trong report 20/10 chỉ có nghĩa là pass
các tiêu chí trung bình ba chế độ đã khai báo, không phải chứng nhận mọi nhóm.

Ngày 21/10 thêm `--hard-case-kd` và `--cohort-validation`: tăng KD cho train
rows SNR<0 dB hoặc fd>=200 Hz khi bị che SRS; checkpoint chọn bằng tỷ lệ
truth NMSE validation tệ nhất qua cả chế độ lẫn các cohort đã đặt trước.
Không dùng test để backprop hoặc chọn checkpoint. Test đã được dùng làm
diagnostics trong các lượt trước; mọi replay tiếp theo vẫn là non-blind.
Kết quả lượt bổ sung chỉ được ghi sau khi thực thi và xác minh.

Full suite đã chạy trên Colab ngày 21/10: **64 ca, 63 pass gồm CUDA,
một fixture historical skip**. Không upload dữ liệu hoặc tạo folder trên Drive.

Teacher là **bản FP32** `artifacts/models/best_optional_srs.pt`. Contract:
DMRS float32 `[B,R,4,2,K]`, SRS `[B,R,5,K]`, Doppler Hz `[B,1]`, output
Re/Im `[B,R,2,K,14]`. Không có age/history; mask 0 gate mọi feature SRS.

## Tiêu chí đã đặt trước khi mở test targets

- Suy giảm = `mean(NMSE_student)/mean(NMSE_teacher)-1 <= 0.01`, tính ở miền
  tuyến tính. 1% tương đương khoảng **0,043214 dB**, không phải 1% của số dB âm.
- Chấm riêng toàn bộ có SRS, toàn bộ thiếu SRS, và batch trộn 50/50 trên cùng
  target. Cận trên CI 95% paired bootstrap theo seed cũng phải <=1%.
- Báo cáo stress theo profile, các bin SNR và Doppler đặt trước. Không chia theo
  mọi giá trị SNR/Doppler liên tục thành gần 1.200 nhóm đơn lẻ rồi coi đó là
  bằng chứng thống kê. Các cohort là phân tích bổ sung, ghi đủ số mẫu/seed;
  ngưỡng xác nhận chính là ba chế độ trên toàn tập và CI theo seed.
- Tốc độ ONNX CPU p50 và p95 đều >=2 lần teacher ở hai chế độ SRS, cùng host,
  phiên bản ORT, FP32, batch=Rx=1, K=300, CPUExecutionProvider, intra/inter=1,
  graph optimization ALL. Warmup 40, mặc định 400 lượt đổi thứ tự ngẫu nhiên.
- Chọn checkpoint bằng **max** của hai tỷ lệ truth NMSE validation có/thiếu SRS.
  Chọn ứng viên nhanh nhất trong các ứng viên đạt gate validation+tốc độ.
  Nếu không có, lưu ứng viên có validation tốt nhất để phân tích, đánh dấu fail.
  Chỉ sau khi niêm phong lựa chọn mới chấm test; không chỉnh model theo test.

## Dữ liệu và thư mục

Dùng đúng năm shard 25 PRB có sẵn trong `PUSCH/pusch_payload_full`:
5.600 train / 1.200 validation / 1.200 test, 700/150/150 seed tách biệt.
Manifest SHA256 ở `docs/experiments/dmrs_srs_v3_waveform_data.json`.
Adapter audit generator, noise/scaling, measured SRS comb và duplicate rows.
Không ghép SRS từ row khác, không sinh feature từ truth.

**Không upload dataset lên Drive, không tạo folder Drive.** Runtime mới ngày
20/10 không còn cache; mount Drive báo `mount failed`. Dùng connector Drive
đang kết nối để tải xuống đúng năm file vào thư mục **`/content` có sẵn**;
kiểm tra size+SHA256 đầy đủ. URL tạm không được lưu trong source/notebook.
Source/checkpoint bundle upload vào session storage, không chứa HDF5.
Mọi output là file có prefix trong thư mục local hiện có. CLI từ chối output
ở mounted Drive hoặc parent chưa có. Các model baseline được giữ nguyên.

## Kiến trúc và giảm chi phí

`OptionalSRSStudent` tái dùng preprocessing/masking/baseline của V3. Có ba dạng:

| Dạng | Mô tả |
|---|---|
| group | Backbone GroupNorm/SiLU của teacher, giảm width/depth, warm-start bằng structured weight pruning |
| batch | Compact BN/ReLU như best-student; fold BN lúc export |
| flat | Gộp hai DMRS pilot vào feature planes, Conv1d theo K, BN/ReLU và FiLM; không đổi I/O hoặc đơn vị |
| flat_group | Conv1d với pre-GroupNorm/SiLU; kiểm tra vai trò normalization khi vẫn gộp pilot |

Flat nhận 14 feature planes: 8 DMRS (4 loại x 2 pilot), 5 SRS và Doppler.
Stem trộn hai pilot trước residual blocks; các block chỉ convolution theo tần số.
Đây là kiến trúc khác được train lại, không giả định tương đương teacher.
Baseline nội suy symbol 3/10 và việc gate SRS giữ nguyên. Flat 16x4/24x4/32x4
có lần lượt 5.964/12.004/20.092 tham số trước folding, teacher có 21.756.

Teacher frozen/eval và không có gradient; cache **FP32 chỉ trên train** cho
cả có SRS và thiếu SRS. Cache dùng trực tiếp đơn vị V3, không chuyển qua input
legacy hoặc chia scale thêm. SRS dropout 50% chọn đúng cache của từng sample.
Teacher chỉ forward khi tạo cache, không lặp trong mỗi optimizer step.

Data được giải nén/pack một lần vào RAM; tensor train/validation và teacher
cache resident trên T4. Không copy target/cache qua PCIe mỗi batch. AdamW,
zero_grad(set_to_none=True), cosine LR, clip gradient 1, validation mỗi 5 epoch,
early stopping theo 12 lần validation, ngân sách mỗi candidate 600 giây được
kiểm tra tại validation. Loss và reduction luôn FP32:

```text
mean(NMSE(student, truth) + lambda * ||student-stop_gradient(teacher)||² / energy(truth))
lambda = 1 trong 70% epoch đầu, 0.2 trong phần refinement cuối
```

Mặc định FP32 vì benchmark T4 của teacher trước đó cho thấy AMP chậm hơn;
`--amp` vẫn có GradScaler và giữ loss FP32. Không khẳng định FP32 nhanh hơn
AMP cho mọi student. Không dùng compile/quantization khi chưa chứng minh có
lợi và giữ accuracy. Thời gian đo là compute, không phải hóa đơn/điện năng.

## Kiểm thử

`tests/test_optional_srs_distillation.py` kiểm tra:
ngưỡng đúng 1%; ratio-of-means; NaN/Inf/negative/zero/misalignment fail-closed;
CI theo seed cluster, point pass nhưng confidence fail; cache đúng cả hai
chế độ/đơn vị và từ chối val/test; teacher weights/buffers bất biến; full-width
warm-start group đúng tuyệt đối; KD stop-gradient; BN folding; SRS masked-value
invariance; mixed batch/Rx independence; không mutate DMRS; checkpoint strict
và train smoke; dynamic B/R/K ONNX parity cho K=72/180/300/600/900/1200.
Những K ngoài dataset chỉ là kiểm thử shape/parity, không chứng minh accuracy.

Local suite ban đầu: **59 ca, 58 pass, một CUDA skip**. Suite trên T4:
**59 ca, 58 pass gồm CUDA, một historical-fixture skip**. Bộ 12 ca distillation
đã được chạy lại sau khi thêm flat, cả local và T4 đều pass.
Sau đó bổ sung kiểm thử giữ initialization khi continuation kém hơn và các
cohort bin: local **61 ca, 60 pass, một CUDA skip**. T4 đã chạy bộ 13 ca
distillation gồm giữ initialization; còn cần cập nhật suite cuối cùng.

## Chạy lại

Build bundle (không chứa dataset):

```powershell
.venv/Scripts/python.exe src/estimation/build_best_colab_bundle.py --distillation
```

Notebook sạch: `notebooks/optional_srs_student_colab.ipynb`. Upload bundle vào
Files của runtime. Tải shard từ folder cũ xuống `/content` hoặc mount readonly.
Ví dụ tìm kiếm; output parent `/content` phải có sẵn:

```bash
python src/estimation/distill_optional_srs.py search \
  --data-dir /content --prefix /content/distill_replay --device cuda \
  --architectures 24:4:flat 32:4:flat --epochs 300 --max-train-seconds 600

python src/estimation/distill_optional_srs.py evaluate \
  --data-dir /content --prefix /content/distill_replay --device cpu --timing-runs 1000
```

`*_search.json` giữ candidates, validation, thời gian, hashes và lựa chọn.
`*_test.json` giữ gates, CI, nhóm, parity, timing và PASS/FAIL.
`*_test_errors.npz` giữ per-row NMSE và seed IDs để replay paired statistics.
PT lưu trước fusion, ONNX dùng inference copy đã fold BN. Không resume optimizer;
`--initial-student` tiếp tục weights bằng optimizer mới và ghi hash nguồn.
`--selected-prefix` cho phép replay bản copy đã chuyển từ Colab sang local,
nhưng ONNX phải đúng hash của ứng viên đã chọn.

## Giới hạn suy luận

Đây là waveform MATLAB mô phỏng, test đã được xem trong các lượt cũ, không
phải blind holdout/OTA. Missing-SRS là che mask mô phỏng. Noise/Doppler là oracle.
Chưa có BLER hoặc chứng cứ accuracy đa allocation. Latency chỉ session.run,
không bao gồm packing, receiver estimation, disk, decoder hoặc restore physical
units; mọi đường được đo cùng biên. Phải đo lại trên CPU triển khai thực tế.

Tham khảo chính thức: [PyTorch KD](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html),
[ORT threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html),
[ORT quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
Regression KD trong dự án dùng squared error, không dùng softmax/temperature
của bài phân loại.
