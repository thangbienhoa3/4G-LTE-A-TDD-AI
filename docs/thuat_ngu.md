# Thuật ngữ thường dùng

| Từ | Giải thích trong project |
| --- | --- |
| LTE / TDD | Hệ thống vô tuyến LTE / chia thời gian cho đường lên và xuống |
| SISO / Rx | Phạm vi một luồng phát/thu của model gốc / nhánh thu |
| PUSCH / UL-SCH | Kênh vật lý / kênh truyền tải mang dữ liệu đường lên |
| DMRS | Pilot giúp ước lượng kênh phục vụ giải điều chế |
| SRS | Tín hiệu sounding cung cấp thêm quan sát kênh, có thể thưa hoặc thiếu |
| Pilot / LS | Tín hiệu biết trước / ước lượng ban đầu bằng chia pilot |
| Subcarrier / K | Sóng mang con / số sóng mang con trong mẫu hoặc allocation |
| RB / PRB | Khối tài nguyên, 12 subcarrier mỗi RB trong lưới đang dùng |
| Symbol / CP | Đơn vị thời gian của lưới / cyclic prefix; project dùng normal CP, 14 symbol |
| Allocation | Vùng RB cấp cho PUSCH, có thể nhỏ hơn toàn cell |
| Channel estimation / CE | Ước lượng hệ số kênh phức trên lưới tần số–thời gian |
| Equalization | Dùng ước lượng kênh bù tác động kênh lên tín hiệu thu |
| LMMSE | Ước lượng tuyến tính dựa trên thống kê kênh/nhiễu |
| Oracle | Thông tin đúng từ simulator, không mặc nhiên có ở bộ thu thật |
| SNR / Doppler | Tỷ số tín hiệu/nhiễu / thông tin biến thiên kênh do chuyển động, Hz |
| RMS | Căn trung bình bình phương, làm scale chuẩn hóa |
| Mask | Mảng 0/1 đánh dấu vị trí SRS hợp lệ |
| Feature / contract | Dữ liệu đầu vào / quy ước ý nghĩa, shape, dtype, đơn vị |
| FP32 / complex64 | Số thực 32-bit / phức gồm hai phần thực 32-bit |
| Shape / layout | Kích thước trục / thứ tự trục và cách lưu bộ nhớ |
| Teacher / student | Model hướng dẫn / model học từ teacher và nhãn |
| Distillation / KD | Huấn luyện student với thông tin output teacher |
| Fine-tune | Điều chỉnh model đã có theo dữ liệu/mục tiêu mới |
| FiLM | Điều chỉnh feature trong mạng theo ngữ cảnh |
| Checkpoint `.pt` | Trọng số và metadata/trạng thái trainer lưu |
| ONNX / ORT | Định dạng graph inference / runtime chạy graph |
| Shard / manifest | Một phần dataset / danh mục mô tả và hash |
| Seed / split | Khởi tạo ngẫu nhiên / phần train, validation, test |
| Leakage / lineage | Dữ liệu đánh giá lọt vào train/chọn model / lịch sử nguồn gốc |
| NMSE | Sai số bình phương chuẩn hóa; phân biệt tuyến tính với dB |
| BER / BLER | Tỷ lệ lỗi bit / block sau giải mã |
| CI | Khoảng tin cậy, thể hiện bất định thống kê |
| Parity | Hai cách thực thi khớp theo tiêu chí đã đặt |
| Bitwise / exact | So khớp chính xác, chặt hơn gần bằng theo tolerance |
| Latency / p50 / p95 | Thời gian xử lý / trung vị / mốc 95% mẫu không vượt quá |
| I/O binding / workspace | Gắn runtime với buffer sẵn / buffer tái sử dụng theo shape |
| Dynamic / static | Graph nhận kích thước thay đổi / graph cố định kích thước |
| AVX2 / FMA | Lệnh vector / nhân cộng của CPU, phụ thuộc hỗ trợ phần cứng |
| Spinning | Thread tiếp tục hoạt động khi chờ, đánh đổi CPU budget lấy latency |
| Fallback | Chuyển sang đường dự phòng khi nhánh ưu tiên không dùng được |
| Smoke test | Chạy ngắn để kiểm tra pipeline, không thay đánh giá đầy đủ |

Quay lại [mục lục](README.md) hoặc [hướng dẫn chạy](huong_dan_chay.md).
