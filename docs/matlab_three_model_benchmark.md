# So sánh best, best-student và V3 trên MATLAB benchmark

Chạy từ thư mục gốc:

```powershell
.venv/Scripts/python.exe src/benchmarks/compare_matlab_models.py
```

Mặc định đọc `matlab/data/lte_benchmark`, ghi vào thư mục mới
`artifacts/results/matlab_three_models`. Không train hoặc chọn checkpoint lại.
Dùng `--output` để giữ riêng các lượt chạy; `--smoke` chỉ chạy batch đầu
và phải lưu ở thư mục khác.

## Phạm vi

- 54.000 mẫu MATLAB pilot-only, 100 PRB, SISO, normal CP.
- EPA/EVA/ETU × Doppler 0/5/30/100/300 Hz.
- Mỗi tổ hợp có 36 SNR từ −5 đến 30 dB, 100 realization/SNR.
- Mỗi tổ hợp xuất hai biểu đồ độc lập: `with_srs`, `without_srs`.
- Mỗi biểu đồ chứa đủ ba mô hình, xuất cả PNG và SVG.

`best` dùng `artifacts/models/best.pt`, `best-student` dùng
`artifacts/models/best_student.pt`; V3 dùng
`artifacts/results/dmrs_srs_v3/waveform_t4_20261018/history_student.pt`
(optional SRS, không age, KD 0,1). Inference ONNX FP32 CPU; đối chiếu
PyTorch checkpoint cho batch đầu ở cả hai chế độ, ngưỡng sai lệch tuyệt đối 1e-5.

## Cách so sánh

Chấm cùng từng hàng và cùng target trên toàn bộ 1.200 subcarrier × 14 symbol.
NMSE mỗi mẫu là tổng bình phương sai số Re/Im chia tổng bình phương target;
mỗi điểm vẽ `10*log10(mean(NMSE mẫu))`, không lấy trung bình các giá trị dB.

Baseline nhận nguyên input schema-v2. V3 dùng lại `adapt_batch`, lấy đúng
576 SRS RE thực đo tại comb 24,26,…,1174; các RE nội suy có mask 0.
DMRS, SRS, noise và channel power dùng cùng đơn vị chuẩn hóa từ observation.
Output V3 được đổi về đơn vị target trước khi chấm. Không dùng target tạo input.

Khi không SRS, baseline đặt hai kênh SRS và age_norm bằng 0; V3 đặt tensor
SRS bằng 0. DMRS và target giữ nguyên. Noise và Doppler là metadata mô phỏng.

`metrics.csv` chứa các điểm vẽ, `*_errors.npz` chứa NMSE từng hàng cùng SNR
và seed; `report.json` chứa SHA-256 data/model, parity và giới hạn so sánh.
Các SNR dùng chung channel seed: phân tích CI sau này phải gom theo seed.

## Giới hạn

V3 được train trên 25 PRB, ở đây đánh giá khả năng tổng quát sang 100 PRB.
Đây là benchmark độ chính xác channel estimation; không đo BER/BLER hoặc
latency. Chế độ thiếu SRS được tạo bằng masking. Không xác minh được toàn bộ
lịch sử dữ liệu train của các baseline, vì vậy không khẳng định blind holdout.
Adapter payload hiện có vẫn giữ nguyên guard; benchmark pilot-only được kiểm
tra riêng theo source SHA-256, cấu hình UE/SRS và quy ước scale/noise.

## Kết quả ngày 19/10/2026

Đã chạy đủ 120 shard, 54.000 mẫu cho mỗi mô hình/chế độ, xuất 30 PNG và
30 SVG, 3.240 điểm CSV. Mỗi trường hợp có đủ 100 seed × 36 SNR; mọi NMSE
hữu hạn. Sai lệch ONNX/PyTorch batch đầu tối đa 1,669e-6.

| Mô hình | Có SRS, NMSE dB | Không SRS, NMSE dB |
|---|---:|---:|
| best | -17,0177 | -15,3633 |
| best-student | -15,3642 | -14,5519 |
| V3 | -15,4520 | -14,9651 |

Các giá trị trên là dB của trung bình NMSE trên toàn bộ mẫu. `best` dẫn đầu
15/15 trường hợp có SRS; khi không SRS, `best` dẫn đầu 8/15 và V3 dẫn đầu
7/15, theo trung bình NMSE của từng tổ hợp kênh/Doppler.

Kiểm thử đã thực thi: adapter 7 pass; metric benchmark 3 pass; V3 25 pass,
1 CUDA skip. `compileall` và `git diff --check` không báo lỗi.
