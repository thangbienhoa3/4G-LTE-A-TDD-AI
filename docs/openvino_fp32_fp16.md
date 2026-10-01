# So sánh OpenVINO FP32/FP16 cho `best.pt`

## Kết luận

**Discard FP16 cho runtime/deployment trên máy thử nghiệm này.** FP16 giữ nguyên
độ chính xác nhưng không tạo ra cải thiện tốc độ có ý nghĩa. Các file FP16 được
giữ lại như artifact của thí nghiệm, không phải model được đề xuất để triển khai.

## Điều kiện thử nghiệm

- Checkpoint: `artifacts/models/best.pt`.
- CPU: Intel Core i7-9750H; OpenVINO 2024.3.
- Tập test: toàn bộ 1.500 mẫu trong `data/siso_h5/test_part0001.h5`.
- Suy luận end-to-end: input `[1, 7, 1200, 2]`, chia thành 5 cửa sổ 300
  subcarrier với overlap 48 rồi ghép lại đủ 1.200 subcarrier.
- Benchmark: batch size 1, synchronous, `PERFORMANCE_HINT=LATENCY`, một CPU
  stream, 50 warm-up và 2.500 lần đo cho mỗi model.
- FP32 và FP16 được chạy xen kẽ sau từng inference để hạn chế sai lệch do turbo,
  nhiệt độ và thứ tự chạy.
- Tiêu chí giữ FP16: NMSE không xấu quá 0,1 dB và p50 nhanh hơn tối thiểu 5%.

FP16 được tạo bằng `ov.save_model(..., compress_to_fp16=True)`. Đây là FP16
constant compression chuẩn của OpenVINO: 67 constant FP32 được lưu thành FP16,
nhưng input/output và kernel CPU vẫn là FP32 trên CPU AVX2 này.

## Kết quả

| Chỉ số | FP32 | FP16 | Nhận xét |
|---|---:|---:|---|
| Global NMSE | 0,012008134 | 0,012009278 | FP16 tăng 0,000414 dB |
| Global NMSE (dB) | -19,205245 | -19,204831 | Gần như tương đương |
| Mean sample NMSE | 0,022227902 | 0,022230092 | Gần như tương đương |
| Latency mean, batch 1 | 5,6232 ms | 5,6307 ms | FP16 chậm hơn 0,13% |
| Latency p50, batch 1 | 5,5119 ms | 5,4911 ms | FP16 nhanh hơn 0,38% |
| Latency p95, batch 1 | 6,3233 ms | 6,5451 ms | FP16 chậm hơn 3,51% |
| Throughput | 177,834 batch/s | 177,596 batch/s | FP16 thấp hơn 0,13% |
| Tổng dung lượng IR | 369.380 byte | 365.349 byte | Chỉ giảm 1,09% |

Sai khác output FP16 so với FP32 cũng rất nhỏ: relative L2 = 0,00025574,
RMSE = 0,00016015 và max absolute error = 0,00111008.

Mặc dù file weight `.bin` giảm từ 85.960 xuống 43.092 byte, file `.xml` tăng do
các node convert bổ sung nên tổng IR chỉ giảm 1,09%. Profiling xác nhận 10 lớp
convolution vẫn dùng `brgconv_avx2_1x1_f32`; 4 lớp fully-connected cũng dùng
kernel FP32. Vì vậy đây không phải đường tính toán FP16 native và không có
speedup ổn định.

## Chạy lại

```powershell
.\.venv\Scripts\python.exe src\compare_openvino_fp32_fp16.py
```

Kết quả máy đọc được nằm tại
`artifacts/results/openvino_fp32_fp16.json`. Hai IR thử nghiệm nằm trong
`artifacts/models/openvino_fp16/`.
