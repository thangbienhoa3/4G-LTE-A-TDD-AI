# Thử nghiệm OpenVINO INT8-GPTQ cho `best.pt`

## Phạm vi

- CPU: Intel Core i7-9750H, OpenVINO 2024.3, NNCF 2.11.
- Lượng hóa 14 lớp trọng số: 10 `Conv2d(1x1)` và 4 GEMM/FiLM.
- Giữ nguyên FP32 cho 4 `GroupConvolution` depthwise 3x3.
- Calibration: 128 cửa sổ dài 300; đánh giá: toàn bộ 1.500 mẫu test.

NNCF 2.11 có backend GPTQ cho INT8, nhưng wrapper công khai từ chối tổ hợp
`INT8 + dataset + gptq`. Script dùng adapter backend OpenVINO có khóa phiên bản
và sẽ dừng nếu phiên bản NNCF khác 2.11.0, thay vì âm thầm chuyển sang RTN.

## Cài đặt và chạy lại

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-openvino-pointwise.txt
.\.venv\Scripts\python.exe src\optimize_openvino_pointwise.py --test-samples 1500 --benchmark-runs 300
```

Kết quả đầy đủ, hash trọng số, loại kernel CPU và thống kê từng lớp nằm trong
`artifacts/models/openvino_pointwise_int8/results.json`.

## Kết quả chính

| Biến thể | Dung lượng IR | NMSE test | Kernel pointwise/GEMM | Median latency `benchmark_app` |
|---|---:|---:|---|---:|
| FP32 | 369,380 B | 0.012008 | `brgconv_avx2_1x1_f32`, `gemm_mlas_f32` | 0.46 ms |
| INT8 weight-only | 362,536 B | 0.013738 | FP32 compute | 0.46 ms |
| INT8-GPTQ | 362,563 B | 0.013738 | FP32 compute | 0.49-0.51 ms |
| W8A8 PTQ | 477,721 B | 0.020745 | `jit_avx2_1x1_I8`, `jit_gemm_I8` | 0.66-0.68 ms |
| W8A8 + SmoothQuant | 477,719 B | 0.020745 | INT8 compute | 0.67-0.68 ms |

`benchmark_app` dùng batch 1, đầu vào `[1, 7, 300, 2]`, synchronous latency
mode, chạy 5 giây. Chênh lệch khoảng 0.02 ms giữa hai IR W8A8 byte-identical
nằm trong nhiễu đo.

## Kết luận theo từng kỹ thuật

- **INT8-GPTQ:** đã chạy đủ 4 bước GPTQ và nén 14/14 lớp, nhưng file trọng số
  giống hệt INT8 weight-only. Ở độ rộng 8 bit, cập nhật Hessian không thay đổi
  quyết định lượng hóa của mô hình này. Không có lợi thế chất lượng hay tốc độ.
- **SmoothQuant:** ba alpha `0.3`, `0.5`, `0.7` tạo trọng số giống hệt PTQ
  thường. Graph residual + GroupNorm không tạo mẫu biến đổi hợp lệ cho bản NNCF
  này, nên tối ưu được đánh dấu là **không áp dụng**.
- **OCS:** không áp dụng. Không kênh nào vượt ngưỡng `max/median >= 4.0`; tỷ lệ
  lớn nhất đo được là khoảng 3.71.
- **AWEQ:** không áp dụng. OpenVINO/NNCF INT8 API này không có transform AWEQ
  riêng; equalization được hỗ trợ là SmoothQuant.
- **Kernel INT8 thật:** W8A8 kích hoạt kernel AVX2 INT8, nhưng mô hình nhỏ và có
  nhiều phép residual/GroupNorm nên overhead quantize/dequantize lớn hơn phần
  tính toán tiết kiệm được. Vì vậy W8A8 vừa kém NMSE vừa chậm hơn FP32.

Với phần cứng và mô hình hiện tại, nên giữ **FP32 OpenVINO**. Nếu cần giảm nhẹ
dung lượng lưu trữ thì INT8 weight-only thường đủ; không nên chọn GPTQ/W8A8 cho
đường chạy sản phẩm này.
