# Hợp đồng dữ liệu và model

“Hợp đồng” là quy ước tên input, shape, dtype, thứ tự trục, đơn vị và chuẩn hóa.
Cùng số phần tử không có nghĩa là cùng dữ liệu. Nguồn đối chiếu:
`srs_history.py`, `optional_srs_numpy_io.py` và
`configs/dmrs_srs_history_v3.json`.

## Ký hiệu

| Ký hiệu | Ý nghĩa |
| --- | --- |
| B | Số mẫu trong batch |
| R / Rx | Số nhánh thu; workspace CPU hiện chạy B=1 |
| K | Số subcarrier của mẫu/allocation, `K = 12 * RB` |
| 2 pilot | DMRS tại symbol 3/10 từ 0; MATLAB là 4/11 |
| 14 | Số symbol với normal CP |
| real/imag | Phần thực/ảo; không đưa tensor complex trực tiếp vào ONNX FP32 |

## 1. Optional-SRS teacher và student

Ba input ONNX cùng dtype float32:

| Tên | Shape | Các kênh theo thứ tự |
| --- | --- | --- |
| `dmrs` | `[B,R,4,2,K]` | Real, imag, noise variance, channel power |
| `srs` | `[B,R,5,K]` | Real, imag, mask, noise variance, channel power |
| `doppler` | `[B,1]` | Doppler vật lý, Hz |
| Output | `[B,R,2,K,14]` | Real/imag kênh chuẩn hóa |

Không có SNR, tuổi SRS hoặc trục history. Mask=0 loại thông tin SRS; không
lấy SRS tùy ý từ UE/mẫu khác điền chỗ trống.

### API CPU nhận dữ liệu vật lý

`entry.infer(h_dmrs, noise_dmrs, h_srs, srs_mask, noise_srs, doppler_hz)`:

| Đối số | Shape / dtype / đơn vị |
| --- | --- |
| `h_dmrs` | `complex64 [1,R,2,K]`, LS sau chia pilot |
| `h_srs` | `complex64 [1,R,K]`, cùng UE/port/allocation |
| Noise DMRS/SRS | Không âm, broadcast theo quan sát; tổng phương sai nhiễu phức sau chia pilot |
| `srs_mask` | Broadcast tới `[1,R,K]`, chỉ 0/1 |
| `doppler_hz` | `[1,1]`, không âm, Hz |
| Kết quả `infer` | `complex64 [1,R,K,14]`, đơn vị kênh vật lý |

Mọi giá trị phải hữu hạn, kể cả SRS bị mask. Workspace không tự xác định
UE/port, vị trí/timestamp SRS hoặc nội suy; caller phải liên kết quan sát và
ánh xạ đúng về K subcarrier cục bộ.

`OptionalSrsNumpyIO` tính riêng từng Rx:

```text
scale² = max(mean(|h_dmrs|² trên hai pilot và K), 1e-8)
scale  = sqrt(scale²)
tín hiệu chuẩn hóa = tín hiệu / scale
noise chuẩn hóa    = noise / scale²
```

Ngưỡng áp dụng vào **năng lượng**. Power
DMRS là `max(mean(|h|²-noise theo K),0)` mỗi pilot. Power SRS là trung bình
trên vị trí mask hợp lệ, chặn không âm. Feature SRS gate theo mask.
`restore()` ghép real/imag và nhân scale. Dùng C-contiguous khi kiểm tra
bitwise; input strided hỗ trợ nhưng có thể khác làm tròn reduction FP32.

### Buffer và tối ưu

- Mỗi workspace chỉ có một lần gọi đang chạy; runner riêng mỗi worker.
- Không thay/resize mảng đã bind. Output dùng chung bộ nhớ; copy nếu cần giữ.
- LRU mặc định giữ bốn cặp `(R,K)`; tham chiếu ở caller có thể giữ buffer lâu hơn.
- Bundle chỉ tối ưu B=R=1/K=300. Shape khác chạy dynamic; chạy được không
  chứng minh accuracy ở mọi băng thông/allocation.

## 2. Dataset và checkpoint

Nhận dataset waveform đã audit cùng manifest
`docs/experiments/dmrs_srs_v3_waveform_data.json`. Adapter
`legacy_history_adapter.py` kiểm tra nguồn, cấu hình, seed và scaling rồi
chuẩn bị các input DMRS/SRS/Doppler. Không phải mọi HDF5 đều tương thích;
không bỏ guard khi adapter từ chối một dataset khác.

Checkpoint `.pt` lưu trọng số và cấu hình; ONNX là graph inference.
Dùng `load_best_optional` cho teacher và `load_optional_student` cho student.
Khi thay feature hoặc đơn vị, cập nhật đồng bộ adapter, model, export,
contract và caller, rồi kiểm tra parity trước triển khai.
