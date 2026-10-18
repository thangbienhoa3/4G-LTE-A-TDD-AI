# Tài liệu tham chiếu mô hình AI ước lượng kênh LTE SISO

Ngày kiểm tra: 06/10/2026. Phạm vi: mã định nghĩa mạng, hai checkpoint chính và 16 file ONNX hiện có trong `artifacts/models/`. Người dùng chưa chỉ định một file cụ thể; tài liệu này mô tả nhóm mô hình liên quan để tái sử dụng trong các lần làm việc sau.

## 1. Mục đích và các file chính

Mô hình dự đoán hệ số kênh phức trên lưới tài nguyên LTE SISO từ hai cột pilot LS, thông tin SRS và ngữ cảnh SNR/Doppler/tuổi SRS. Đầu ra là ước lượng kênh, không phải bit giải mã hay trực tiếp kết quả equalization.

| File (tính từ gốc dự án) | Vai trò |
| --- | --- |
| `src/estimation/channel_model.py` | `SISOChannelEstimator`: mạng tham chiếu và tiền xử lý `FeaturePreprocessor`. |
| `src/estimation/compact_channel_model.py` | `CompactSISOChannelEstimator`: mạng student nhỏ hơn, hỗ trợ gộp BatchNorm khi suy luận. |
| `src/estimation/channel_contract.py` | Định nghĩa tên/thứ tự feature, tensor, vị trí pilot, schema và fingerprint. |
| `src/estimation/channel_ops.py` | Khôi phục mô hình từ checkpoint và các thao tác suy luận/đánh giá dùng chung. |
| `artifacts/models/best.pt` | Checkpoint mạng tham chiếu. |
| `artifacts/models/best_student.pt` | Checkpoint student; variant nằm trong `config.model_variant`. |
| `configs/pusch_student_contract.json` | Hợp đồng triển khai PUSCH, gồm hash và quy tắc hoàn nguyên biên độ. |

Checkpoint `.pt` chứa trọng số cùng cấu hình và trạng thái huấn luyện. ONNX chứa đồ thị và trọng số phục vụ suy luận; không thay thế toàn bộ trạng thái để tiếp tục huấn luyện. Các file dữ liệu `.h5` trong `matlab/data/` không được coi là trọng số mô hình chỉ vì có cùng phần mở rộng với định dạng Keras.

## 2. Hợp đồng đầu vào và đầu ra

- Input PyTorch: `[B, F, M_sc, 2]`; với hai checkpoint hiện tại, `F = 7`.
- Output: `[B, 2, M_sc, 14]`; trục thứ hai lần lượt là phần thực và phần ảo.
- `B`: batch; `M_sc`: số subcarrier; 12 subcarrier mỗi RB. Mã mạng nhận `M_sc > 0`, nhưng từng ONNX và pipeline dữ liệu có thể giới hạn kích thước.
- Hai pilot ở symbol `(3, 10)` theo chỉ số bắt đầu từ 0, tương ứng `(4, 11)` trong MATLAB.
- ONNX đã kiểm tra có input tên `input`, output tên `output`, input kiểu FLOAT (FP32). Khi suy luận, giữ đúng thứ tự trục và dtype, không truyền trực tiếp tensor complex.

Thứ tự feature của `lte_h5_v2`:

| Chỉ số 0-based | Tên | Ý nghĩa |
| --- | --- | --- |
| 0 | `h_ls_real` | Phần thực của kênh LS. |
| 1 | `h_ls_imag` | Phần ảo của kênh LS. |
| 2 | `h_srs_real` | Phần thực của kênh SRS. |
| 3 | `h_srs_imag` | Phần ảo của kênh SRS. |
| 4 | `snr_norm` | SNR chuẩn hóa; miền vật lý trong cấu hình PUSCH là −5 đến 30 dB. |
| 5 | `doppler_norm` | Doppler chuẩn hóa; miền vật lý 0 đến 300 Hz. |
| 6 | `srs_age_norm` | Tuổi SRS chuẩn hóa; miền vật lý 1 đến 10 ms. |

Ba feature ngữ cảnh có miền hợp đồng `[0, 1]`. Với `lte_h5_v2`, tiền xử lý bên trong mạng dùng identity: dữ liệu phải được chuẩn hóa trước khi truyền vào. Hợp đồng PUSCH yêu cầu nhân đầu ra với LS RMS để hoàn nguyên biên độ. Phải dùng adapter tương ứng với nguồn dữ liệu, tránh chuẩn hóa hoặc hoàn nguyên hai lần.

Hợp đồng cũ `physical_v1` có ý nghĩa khác: dùng `noise_variance`, `doppler_hz`, `srs_age_ms`, chuẩn hóa tín hiệu bằng LS RMS trong mạng và biến đổi ngữ cảnh bằng log. Không hoán đổi hai hợp đồng dù tensor đều có 7 feature.

Fingerprint của cả hai checkpoint đã đọc:

```text
2366de1154759890117d8c374fe476224917ccce2464af2f8e2841c0d81642df
```

## 3. Kiến trúc

Cả hai mạng dùng luồng: tiền xử lý → convolution 1×1 (stem) → các residual block → điều kiện hóa FiLM → gộp hai vị trí pilot vào trục channel → head 1×1 → correction cho 14 symbol.

Đầu ra bằng nội suy tuyến tính LS cộng correction đã nhân output scale theo hợp đồng. Hệ số nội suy bị chặn trong `[0, 1]`, nên ngoài khoảng hai pilot, baseline giữ giá trị pilot gần nhất. Head khởi tạo bằng 0 giúp mạng mới bắt đầu từ baseline; điều này không có nghĩa checkpoint đã huấn luyện vẫn có head bằng 0.

Mạng tham chiếu dùng GroupNorm, SiLU, depthwise convolution 3×3 và pointwise convolution mở rộng/thu hẹp channel. Dilation theo tần số lần lượt là 1, 2, 4, 8; mỗi block có một bộ sinh FiLM riêng.

Student hiện tại dùng BatchNorm, ReLU, 3 residual block với dilation 1, 2, 4 và một phép chiếu FiLM chung, chia kết quả cho từng block. `fused_for_inference()` tạo bản sao đã gộp BatchNorm vào convolution và yêu cầu gọi `eval()` trước. Việc student ít tham số hơn không tự chứng minh tốc độ hoặc chất lượng tốt hơn trên mọi thiết bị.

## 4. Thông tin checkpoint đã xác minh

| Thuộc tính | `best.pt` | `best_student.pt` |
| --- | --- | --- |
| Lớp mạng khôi phục | `SISOChannelEstimator` | `CompactSISOChannelEstimator` |
| Hidden channels / blocks | 32 / 4 | 16 / 3 |
| FiLM | Có | Có |
| Số tham số mạng | 21.404 | 5.180 |
| Contract | `lte_h5_v2` | `lte_h5_v2` |
| Epoch lưu (0-based) | 82 | 49 |
| Epoch hiển thị (1-based) | 83 | 50 |
| `best_nmse` lưu trong checkpoint | 0,019728321582078934 | 0,029468437656760216 |
| Chunk size / overlap trong cấu hình | 300 / 48 | 300 / 48 |

Số tham số được tính từ `model.parameters()`, không cộng buffer như `alpha` hoặc thống kê BatchNorm. `best_nmse` là metadata đã lưu, không phải kết quả đánh giá test mới của lần lập tài liệu này.

Cả hai checkpoint chứa `model`, `config`, `feature_spec`, `feature_spec_fingerprint`, `input_contract`, `feature_names`, `pilot_indices`, trạng thái optimizer/scheduler/scaler và RNG. Student có thêm thông tin `teacher`. Nên dùng `build_model_from_checkpoint()` thay vì tự đoán kiến trúc từ tên file.

## 5. Các bản ONNX hiện có

Tất cả 16 file đã qua `onnx.checker.check_model`; opset ONNX chính là 17.

| Thư mục / file | Kích thước input và lưu ý |
| --- | --- |
| `student_fullgrid/student_direct_dynamic.onnx` | Batch và subcarrier động. |
| `student_fullgrid/student_direct_1200_static.onnx` | Batch động; cố định 1.200 subcarrier. |
| `student_fullgrid/student_window300.onnx` | Batch động; cố định 300 subcarrier. |
| `openvino_comparison/best.onnx`, `best_2.onnx`, `best_student.onnx` | Batch và subcarrier động. |
| `openvino_comparison/reference.onnx`, `compact.onnx` | Batch động; cố định 300 subcarrier. |
| `onnxruntime_optimized/best_{disable,basic,extended,all}.onnx` | Bốn bản tối ưu runtime của nhóm reference; batch và subcarrier động. |
| `onnxruntime_optimized/best_student_{disable,basic,extended,all}.onnx` | Bốn bản tối ưu runtime của nhóm student; batch và subcarrier động. |

Một số đồ thị để kích thước output dưới tên symbolic như `Addoutput_dim_1`; không suy ra kích thước số chỉ từ tên này. Hợp đồng mã mạng là `[B, 2, M_sc, 14]`; cần kiểm tra output thực khi tích hợp runtime.

Các bản `onnxruntime_optimized` khai báo thêm domain runtime, gồm `com.microsoft` và `com.microsoft.nchwc`. Kiểm tra khả năng hỗ trợ operator của runtime đích trước khi chuyển sang backend khác. Chưa xác minh mỗi ONNX tương ứng chính xác với checkpoint nào bằng hash hoặc phép so sánh output; tên file chỉ là dấu hiệu nhận diện.

## 6. Cách dùng lại trong các lần sau

Tham khảo [so sánh FSRCNN của Onishi et al. (2024)](paper_fsrcnn_comparison.md)
và bản PDF được lưu trong `docs/references/` khi khảo sát learned interpolation
hoặc oracle LMMSE. Tài liệu phân biệt baseline của bài báo với Wiener toàn lưới
trong `matlab/benchmark_pusch_rb.m`; kết quả bài báo chưa được tái hiện ở project.

1. Đọc `AGENTS.md`, tài liệu này và mã liên quan trước khi thay đổi. Tại thời điểm khảo sát không tìm thấy `SKILL.md` trong các file dự án được liệt kê; không tạo bài học lỗi khi chưa có lỗi và kết quả sửa được xác minh.
2. Xác định rõ đang dùng mã mạng, checkpoint hay ONNX, và dùng input toàn băng hay cửa sổ. Đọc cấu hình checkpoint thực tế thay vì lấy giá trị mặc định của lớp.
3. Kiểm tra feature spec/fingerprint, thứ tự real/imag, vị trí pilot, chuẩn hóa, dtype và shape. Khi đổi feature, cập nhật đồng bộ dataset, training, export và adapter triển khai.
4. Dùng loader hiện có với `torch.load(..., map_location='cpu', weights_only=True)`, gọi `eval()` và suy luận trong `torch.inference_mode()`.
5. Trước triển khai, chạy parity PyTorch/ONNX với cùng input thực và đánh giá trên test phù hợp. Đo latency trên runtime/thiết bị đích trước khi khẳng định tối ưu hiệu năng.
6. Khi thay checkpoint hoặc export mới, cập nhật bảng, fingerprint, hash trong hợp đồng triển khai và kết quả kiểm tra; mô tả này là ảnh chụp hiện trạng, không tự đồng bộ với file nhị phân.

Các entry point tham khảo: `src/estimation/evaluate_siso_checkpoint.py`, `src/benchmarks/compare_torch_onnx_fp32.py`, `src/benchmarks/compare_openvino_checkpoints.py`, `src/deployment/pusch_onnx_runtime.py`. Xem thêm `docs/mlops_feature_architecture.md`, `docs/compact_student_colab.md`, `docs/pusch_benchmark.md` và `docs/pusch_finetune_colab.md`.

## 7. Kiểm tra đã thực hiện và giới hạn

- Đọc mã định nghĩa hai mạng, hợp đồng feature và caller đánh giá/export liên quan.
- Đọc hai checkpoint bằng `weights_only=True`; khôi phục mạng qua loader dự án và xác minh fingerprint.
- Chạy forward CPU với tensor zero `[1, 7, 300, 2]` cho cả hai checkpoint: output `[1, 2, 300, 14]`, mọi giá trị hữu hạn.
- Kiểm tra cấu trúc cả 16 ONNX thành công.

Lần này chưa chạy đánh giá NMSE trên dữ liệu test, parity ONNX hay benchmark tốc độ. Tài liệu không xác nhận nguồn seed huấn luyện; cấu hình PUSCH đang ghi `declared_unverified`.
