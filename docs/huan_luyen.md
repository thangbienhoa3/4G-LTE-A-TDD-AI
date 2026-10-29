# Huấn luyện optional-SRS student

Dùng dataset và teacher đã bàn giao. Mỗi run dùng prefix mới để giữ kết quả
cũ. Để chạy model có sẵn, xem [hướng dẫn chạy](huong_dan_chay.md).

## 1. Chuẩn bị teacher và dataset

Luồng này cần đúng waveform đã audit, không dùng tùy ý dataset khác. Adapter
kiểm tra hash source và cấu hình ghi trong dataset. Nhận đủ năm shard trong
`docs/experiments/dmrs_srs_v3_waveform_data.json`, đặt local, ví dụ
`data/optional_waveform/`.

Dùng teacher `artifacts/models/best_optional_srs.pt/.onnx` đã bàn giao để
distill student. Notebook là `notebooks/optional_srs_student_colab.ipynb`;
tạo bundle mới từ checkout hiện tại trước khi upload vào Colab:

```powershell
& .venv/Scripts/python.exe src/estimation/build_best_colab_bundle.py --distillation
```

Builder chỉ đóng gói teacher optional-SRS cùng source và manifest dữ liệu.
ZIP được sinh ra là file tạm để upload, không phải bản source cần lưu lâu dài.
CLI bên dưới chạy trực tiếp từ source và teacher đã nhận.

## 2. Distill, đánh giá và xuất student

```powershell
$env:PYTHONPATH = 'src'
& .venv/Scripts/python.exe src/estimation/distill_optional_srs.py --help
```

Ví dụ tìm ứng viên ngắn trên CPU, cần dữ liệu đã audit và parent prefix tồn tại:

```powershell
New-Item -ItemType Directory -Force artifacts/results/optional_replay
& .venv/Scripts/python.exe src/estimation/distill_optional_srs.py search --data-dir data/optional_waveform --prefix artifacts/results/optional_replay/run01 --device cpu --architectures 32:4:flat --epochs 1 --max-train-seconds 60
& .venv/Scripts/python.exe src/estimation/distill_optional_srs.py evaluate --data-dir data/optional_waveform --prefix artifacts/results/optional_replay/run01 --device cpu --timing-runs 20
```

Đây là thử pipeline, không tái tạo model đã chọn hoặc bảo đảm đạt chất lượng.
Evaluate mở test targets; chỉ chạy sau khi chốt lựa chọn theo validation.

Suy giảm 1% tính theo tỷ lệ **NMSE tuyến tính**, không phải số dB âm. Đọc cả
nhóm thiếu SRS/SNR thấp/Doppler cao, không chỉ PASS toàn tập. Student từng
được ghi nhận chưa đạt 1% trên mọi stress cohort. Xem
[báo cáo distillation](optional_srs_student_distillation.md) cho lịch train,
chọn model và giới hạn test đã được xem trước.

## 3. Hồ sơ mỗi run

Giữ commit, lệnh/config, phiên bản, seed, manifest dataset, hash teacher/initial
checkpoint, cách chọn best, log validation, checkpoint, ONNX và báo cáo parity.
Tách thời gian train, inference và cả pipeline để người nhận tái lập được.
