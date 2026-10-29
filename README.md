# Ước lượng kênh LTE bằng AI — tài liệu bàn giao

Project dùng mạng học sâu để ước lượng kênh vô tuyến LTE từ pilot DMRS và SRS.
Kết quả là hệ số kênh phức để bộ thu tiếp tục cân bằng và giải mã tín hiệu.
Bộ tài liệu này tập trung vào optional-SRS teacher/student và suy luận CPU.

Tài liệu được đối chiếu với source tại Git `76d5902` ngày **29/10/2026**.
Đây là mốc source trước đợt cập nhật tài liệu này, không phải xác nhận đã chạy lại
mọi thí nghiệm. Không cần huấn luyện lại để thử model đã bàn giao.

## Bắt đầu từ đâu?

1. Đọc [tổng quan và cấu trúc source](docs/tong_quan.md) để biết từng phần làm gì.
2. Làm theo [cài đặt môi trường](docs/cai_dat.md).
3. Chạy ví dụ trong [hướng dẫn chạy](docs/huong_dan_chay.md).
4. Khi cần sửa code, đọc [hợp đồng dữ liệu và model](docs/hop_dong_du_lieu.md).
5. Người nhận bàn giao kiểm tra [danh sách bàn giao và bảo trì](docs/ban_giao.md).

[Mục lục đầy đủ và thứ tự đọc theo vai trò](docs/README.md) giúp tra cứu tài liệu
huấn luyện, benchmark và các thí nghiệm cũ.

## Chọn đúng luồng chạy

| Nhu cầu | Luồng cần dùng | Điểm bắt đầu |
| --- | --- | --- |
| Thử suy luận CPU với SRS có thể thiếu | Optional-SRS student, `best_optional_student.onnx` | Ví dụ Python trong [hướng dẫn chạy](docs/huong_dan_chay.md) |

Teacher và student dùng cùng hợp đồng DMRS/SRS/Doppler. Xem
[hợp đồng dữ liệu](docs/hop_dong_du_lieu.md) trước khi thay model.

## Những gì Git có và chưa có

Git chứa source, cấu hình, notebook, tài liệu và một số báo cáo thí nghiệm.
Các thư mục `data/`, `artifacts/models/`, `artifacts/results/` và thư viện native
đã build bị bỏ qua bởi `.gitignore`. Người nhận phải nhận riêng dataset, model,
bundle tối ưu và báo cáo cần tái lập. Clone repo chưa đủ để chạy inference.

Các phần chính được hướng dẫn ở đây là `src/data`, `src/estimation`,
`src/deployment` và `src/benchmarks`. Không có `src/equalizer`, `src/receiver` hoặc bộ test Python
`tests/` mà một số tài liệu lịch sử từng nhắc đến.

Các lệnh trong tài liệu mới chạy từ thư mục gốc project và dùng PowerShell
trên Windows. Tên file/API giữ nguyên theo source; phần giải thích viết bằng
tiếng Việt. Thuật ngữ được giải thích tại [bảng thuật ngữ](docs/thuat_ngu.md).
