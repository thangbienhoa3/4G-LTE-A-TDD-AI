# Training lại V3 không age, optional SRS và distillation

Cập nhật **19/10/2026**, trực tiếp trên các file V3 hiện có. Thiết kế hiện tại
và độ phức tạp ở [dmrs_srs_history_v3.md](dmrs_srs_history_v3.md).

## Dữ liệu và lớp chuyển

Dùng lại 5 shard 25 PRB từ
[PUSCH/pusch_payload_full](https://drive.google.com/drive/folders/1MIjWkVGCaVrZlZ-uVhWXx9JXXGBG6uOM).
Folder đã tìm có 43 shard cho 6/15/25/50/75/100 PRB; lượt này chưa train các
allocation khác. Cũng đã tìm thấy
[4G-LTE-A-AI/data](https://drive.google.com/drive/folders/1HlBC-OYpa-G6bpo-iAOm-LhIg2JVjAU3)
nhưng không nhập thêm vào lượt so sánh này.

| Split | Mẫu | Seed độc lập | Seed ID |
|---|---:|---:|---|
| Train | 5.600 | 700 | 22001–22700 |
| Validation | 1.200 | 150 | 22701–22850 |
| Test | 1.200 | 150 | 22851–23000 |

Có 8 mẫu/seed; các split tách seed, cấm lặp `(seed_id,sample_in_seed)`.
SHA256 data ở `experiments/dmrs_srs_v3_waveform_data.json`, đã xác minh local
và Colab. Không dùng benchmark/test-only làm train.

Đây là waveform MATLAB UL-SCH/QPSK, 100-RB cell, 25-RB allocation bắt đầu PRB
37, TDD config 0, normal CP; không phải dữ liệu OTA. Adapter chỉ nhận source
hash đã audit `440748b7f6c5bf02e1e389d7947307a6c6b73ed1d1f9de2aad35ce2a8a854226`
và đúng cấu hình/scaling, giữ fail-closed khi thiếu metadata hoặc sai contract.

Đã đọc generator và loader v2. Với cấu hình fixed-comb một port này, theo
[TS 36.211 §5.5.3.2](https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/11.01.00_60/ts_136211v110100p.pdf),
comb là `24,26,...,1174` zero-based trên active UL grid. Trong allocation
`444..743`, chỉ `0,2,...,298` local là **150 RE thực đo**; các RE nội suy có
mask 0. Adapter kiểm tra midpoint để không coi mảng nội suy là phép đo gốc.
MATLAB local không chạy thành công ở lượt audit trước; không ghi nhận đã
thực thi lteSRSIndices, chỉ đối chiếu chuẩn và số học trong dữ liệu.

**Thay đổi chính:** mỗi row chỉ cung cấp SRS gắn với PUSCH của chính row đó.
Không join theo seed/thời gian, không dùng bốn lần đo cũ, không chuyển age vào
student. Timestamps/age trong metadata chỉ để audit association của archive
và đáp ứng contract teacher v2, không phải input V3. Dataset này tất cả row
có SRS; chế độ thiếu SRS được mô phỏng bằng mask khi train/evaluate.

Noise lấy `noise_variance_scaled`, kiểm tra bằng
`10^(-snr_db/10)/rms_scale^2`; noise/Doppler là oracle mô phỏng.
Channel power được estimate từ LS và noise; không đọc target để tạo feature.

## Kế hoạch thực thi

[Notebook Colab hiện có](https://colab.research.google.com/drive/16Z1v3aQBUW2ui81yNYxCSYFd9U8jeEYQ)
được sửa trực tiếp, dùng Tesla T4. Local source/notebook/ONNX/checkpoint/report
hiện có được cập nhật, không tạo nhánh module/model mới.

Ba lượt có cùng initialization từ `best_student.pt`, seed 20261018,
80 epoch tối đa, batch 64, AdamW LR 3e-4, cosine xuống 5% LR đầu,
freeze blocks/BN statistics hai epoch đầu, clip gradient 1, patience 12,
SRS dropout 50%, budget 600 giây train mỗi lượt kiểm tra cuối epoch:

1. Đối chứng no-age: KD weight 0.
2. No-age + teacher `best.pt`: KD weight 0,3.
3. KD weight 0,1 sau khi 0,3 chưa cải thiện validation so với đối chứng.

Giữa hai ứng viên KD dương, chọn weight 0,1 bằng validation (không chọn theo test).
Best checkpoint mỗi lượt chọn bằng trung bình truth validation NMSE của hai
chế độ có/không SRS. Lượt cuối KD được lưu dưới tên checkpoint/ONNX cũ.
`report.json.previous_runs` giữ summary đối chứng trước khi thay file kết quả.
Teacher không được chọn hoặc fine-tune lại theo test.

Đánh giá cùng 1.200 test rows: toàn bộ có SRS, toàn bộ thiếu SRS và batch trộn
50/50; kiểm tra batch trộn không thay kết quả sample khác. So với teacher và
student gốc ở điều kiện SRS tương ứng, không so DMRS-only với teacher có SRS.
CI bootstrap theo 150 seed, không coi 1.200 mẫu là độc lập.

## Kiểm thử và giới hạn

Local đã chạy 33 ca: 32 pass, một ca CUDA skip vì PyTorch CPU.
Smoke test trên đủ ba split đã chạy KD, export, teacher parity và đánh giá
có/không/trộn SRS. `compileall` đã chạy cho các file Python sửa đổi.
Các test mới về loss, teacher freeze, matching dropout, shape không age,
masked values và input DMRS bất biến đều đặt trong file test hiện có.

Các kết quả V3 age/history trước thay đổi (full history −13,9398 dB,
latest-only −13,9542 dB), student −13,7260 dB và teacher −15,2750 dB là mốc
tham khảo của lượt 18/10, không phải kết quả của model mới. Lịch sử đầy đủ
có trong Git tới `19d02af`.

Test set đã được xem ở các lượt trước; đây không phải blind final holdout.
Chưa có BLER, dataset missing-SRS thực tế, noise/Doppler receiver estimate,
hoặc kiểm tra tổng quát sang allocation khác. Không đưa model mới thay các
baseline gốc. Chi phí và số liệu đã thực thi được ghi dưới đây.


## Kết quả thực thi trên T4

| Mô hình | Có SRS, NMSE dB | Không SRS, NMSE dB | Batch trộn 50/50, NMSE dB |
|---|---:|---:|---:|
| Student gốc | −13,7260 | −12,9724 | — |
| Teacher best.pt/best.onnx | −15,2750 | −13,9899 | — |
| V3 no-age, không KD | −14,0660 | **−13,5943** | **−13,8071** |
| V3 no-age, KD 0,3 | **−14,0754** | −13,5460 | −13,7883 |
| **V3 được lưu: no-age, KD 0,1** | **−14,0731** | **−13,5791** | **−13,8036** |

Mỗi cột chấm cùng 1.200 target; ở cột không SRS, teacher/student gốc cũng bị
che SRS và đặt age_norm=0. Batch trộn dùng đúng cùng tập mẫu, che các row chẵn;
không phải dataset missing-SRS độc lập mới.

Bản mới KD 0,1 tốt hơn V3 age/history cũ khoảng 0,1333 dB khi có SRS và
0,1668 dB khi thiếu SRS. Không quy cải thiện này chỉ cho việc bỏ age hoặc KD,
vì lịch LR, số epoch, SRS association và dropout cũng đã thay đổi.

**KD chưa cho lợi ích rõ ràng so với đối chứng cùng cấu hình:** KD 0,1 nhỉnh
hơn 0,0071 dB ở cột có SRS nhưng kém 0,0152 dB khi thiếu SRS và 0,0035 dB ở
batch trộn. Không tuyên bố KD làm giảm lỗi ở mọi chế độ.

Balanced truth validation NMSE: không KD `0,04390044`; KD 0,3 `0,04415378`;
KD 0,1 `0,04395694`. Nếu chỉ tối ưu metric validation, đối chứng không KD vẫn
nhỉnh hơn. Bản được lưu có KD theo yêu cầu, chọn weight 0,1 tốt hơn weight 0,3
trên validation. Không dùng test để chọn weight hoặc checkpoint.

Teacher vẫn tốt hơn V3 mới 1,2019 dB khi có SRS và 0,4108 dB khi thiếu SRS.
CI theo seed cho V3 minus teacher lần lượt `[0,00823554; 0,01087883]` và
`[0,00197689; 0,00605122]` ở miền linear NMSE. V3 có SRS tốt hơn student gốc;
CI 95% V3 minus student là `[-0,00403271; -0,00257129]`.

## Chi phí và artifact đã cập nhật

Ba lượt đều chạy 80 epoch. Lượt không KD: 86,651 giây train; KD 0,3:
103,150 giây; KD 0,1: **104,680 giây**, best epoch **75**. Tổng train thực đo
**294,482 giây**; 21.120 optimizer steps cho ba lượt. Script của ứng viên
được chọn mất **119,745 giây**, gồm pack/train/evaluate/export, chưa tính
upload, download data, cài package hoặc lượt đối chứng.

Teacher cache của ứng viên được chọn: 1,527 giây tạo cache, **358,89 MiB**
FP32 tại CPU, hai chế độ có/không SRS trên train split. Tensor data ba split
chiếm **503,57 MiB**. Peak PyTorch CUDA allocated **133,41 MiB**, không phải
tổng CUDA context/reserved memory hoặc tổng RAM CPU. Không đo điện năng hay
hóa đơn Colab. Teacher không tồn tại trong graph suy luận student.

Benchmark local Windows, ONNX CPUExecutionProvider, FP32, batch=Rx=1, K=300,
một intra/inter-op thread, warmup 20 và 200 lần đo luân phiên:

| Model | Tham số | Conv/Linear MMAC | p50 / p95, ms |
|---|---:|---:|---:|
| best.onnx | 21.404 | 11,194368 | 0,8714 / 0,9714 |
| best_student.onnx | 5.180 | 2,438688 | 0,3180 / 0,3537 |
| V3 không age + KD 0,1 | **5.324** | **2,467584** | **0,4535 / 0,4945** |

Chỉ đo session.run, không gồm packing, validation Python, I/O hoặc GPU T4.
MAC không đếm normalization/activation/elementwise/memory traffic. Không
đồng nhất tốc độ với tỷ lệ tham số.

Local và Colab cùng chạy 33 test: 32 pass, một skip. Local skip CUDA; Colab
chạy CUDA smoke và skip fixture historical cũ. Đã kiểm tra source hashes,
checkpoint, onnx.checker, fingerprint và replay local 8 mẫu ở **cả hai chế
độ SRS**. PyTorch/ONNX max drift local `7,15256e-7`; lỗi replay khớp lỗi Colab.
Parity test toàn bộ pipeline Colab tối đa `1,07288e-6`, nhỏ hơn `1e-5`.
Script teacher comparison cũng chấm lại đủ 1.200 mẫu và khớp các lỗi đã lưu.

Tên file kết quả được giữ nguyên trong
`artifacts/results/dmrs_srs_v3/waveform_t4_20261018/` dù ngày cập nhật là 19/10:
`history_student.pt`, `history_student.onnx`, `report.json`, `primary_errors.npz`,
`colab_summary.json`, các log, notebook đã chạy, `results.zip` và ảnh proof.
Các JSON trong `docs/experiments/dmrs_srs_v3_waveform_t4_*` cùng
`dmrs_srs_v3_teacher_comparison.json` đã cập nhật trực tiếp.

Fingerprint: `4ab3e4a5311e9c587522affc1fb7a4d7bffaa2680bfcf4631f423d79023150d8`.
ONNX SHA256: `43b15ae7007e0cf0038fb4bc825e43ead45e74055fa996fb98dac8d36100b94d`.

Hai notebook V3 local hiện có đã sửa về cùng workflow no-age + KD. Replay
bundle hiện có được thay nội dung, chứa đúng source, original teacher/student
và data manifest, không chứa data HDF5 hoặc URL download có token. Code cells
đã kiểm tra syntax; bản replay sạch chưa chạy lại toàn bộ ba lượt. Bản Colab
được liên kết ở trên là lượt đã chạy thực tế.
