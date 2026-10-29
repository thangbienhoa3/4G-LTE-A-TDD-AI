# Hướng dẫn chạy và đọc kết quả

Lệnh PowerShell chạy ở gốc repo, sau [cài đặt](cai_dat.md). Ví dụ 1 không cần
MATLAB, dataset hoặc GPU; chỉ cần model ONNX tương ứng.

## 1. Thử optional-SRS student trên CPU

Chạy nguyên khối trong PowerShell. Dữ liệu tổng hợp chỉ kiểm tra đường
inference, không dùng để kết luận chất lượng ước lượng kênh.

```powershell
$env:PYTHONPATH = 'src'
@'
import numpy as np
from deployment.optional_srs_ort import OptionalSrsOrt

rng = np.random.default_rng(42)
r, k = 1, 300
h_dmrs = (rng.normal(size=(1, r, 2, k))
          + 1j * rng.normal(size=(1, r, 2, k))).astype(np.complex64)
h_srs = (rng.normal(size=(1, r, k))
         + 1j * rng.normal(size=(1, r, k))).astype(np.complex64)
mask = np.zeros((1, r, k), dtype=np.float32)
mask[..., ::2] = 1
doppler = np.array([[70]], dtype=np.float32)

runner = OptionalSrsOrt()
entry = runner.workspace(receivers=r, subcarriers=k)
for name, srs_mask in [('co_srs', mask), ('thieu_srs', np.zeros_like(mask))]:
    channel = entry.infer(h_dmrs, 0.01, h_srs, srs_mask, 0.01, doppler)
    assert channel.shape == (1, r, k, 14)
    assert channel.dtype == np.complex64 and np.isfinite(channel).all()
    print(name, channel.shape, channel.dtype)
print('route:', runner.optimization_mode)
print('reason:', runner.optimization_reason)
'@ | & .venv/Scripts/python.exe -
```

Kết quả cần thấy: hai dòng shape `(1, 1, 300, 14)`, dtype `complex64`, không
exception. Nhánh `dynamic_bound` hợp lệ khi chưa có bundle tối ưu. Nhánh khác
gồm `static_bound`, `static_avx2_bound`, `static_avx2_executor_bound`, tùy máy.

Quan sát đã là LS sau chia pilot, không phải raw IQ waveform. `0.01` là tổng
phương sai nhiễu phức sau chia pilot trong cùng đơn vị quan sát. Mask chỉ 0/1;
thiếu SRS thì mask toàn 0 và vẫn truyền SRS/noise hữu hạn. Doppler `[1,1]`, Hz.

Output dùng chung bộ nhớ workspace, bị ghi đè ở lần gọi sau. Muốn giữ:
`saved = channel.copy()`. Mỗi worker đồng thời dùng runner riêng.

Để đối chiếu không dùng bundle: `OptionalSrsOrt(optimize_student=False)`.
`runner.session` luôn dynamic; `entry.session` mới là session của workspace.
`optimization_mode` không mô tả nhánh thực thi cho mọi shape.

## 2. Đo nhanh shape và tốc độ nhiều RB

```powershell
& .venv/Scripts/python.exe src/benchmarks/benchmark_optional_student_rb_light.py
```

Script dùng student mới, dữ liệu tổng hợp, B=Rx=1, K=300/600/900/1200. Nó so
output với dynamic rồi lưu `artifacts/results/optional_student_rb_light.json`.
Chạy lại có thể ghi đè báo cáo; lưu bản cũ trước nếu cần giữ chứng cứ.

Đọc `results`, `route`, thông tin parity và timing theo cấu trúc JSON script
xuất ra. Timing chỉ tính lời gọi ORT, không tính chuẩn bị/hoàn nguyên I/O.
Đây không phải NMSE waveform thật hoặc latency cả bộ thu.

## 3. Đánh giá model trên dữ liệu có sẵn

Để đánh giá student với teacher, dùng quy trình `evaluate` trong
[hướng dẫn huấn luyện](huan_luyen.md). Đọc cả NMSE tuyến tính, khoảng tin cậy
và các nhóm có/thiếu SRS. Đo tốc độ tổng hợp không thay thế đánh giá accuracy.
Nếu gặp lỗi, xem [xử lý lỗi](ban_giao.md).
