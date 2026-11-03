# Mục lục tài liệu bàn giao

Mốc đối chiếu source: `76d5902`, ngày 29/10/2026. Bắt đầu ở
[README của project](../README.md). Đường dẫn lệnh được tính từ gốc repo.

## Thứ tự đọc cho người mới

| Thứ tự | Tài liệu | Sau khi đọc cần nắm được |
| --- | --- | --- |
| 1 | [Tổng quan](tong_quan.md) | Project giải quyết gì, cấu trúc source và luồng xử lý |
| 2 | [Cài đặt](cai_dat.md) | Môi trường, thư viện và model cần chuẩn bị |
| 3 | [Hướng dẫn chạy](huong_dan_chay.md) | Thử inference CPU và đọc kết quả |
| 4 | [Hợp đồng dữ liệu](hop_dong_du_lieu.md) | Shape, đơn vị và chuẩn hóa của từng model |
| 5 | [Huấn luyện](huan_luyen.md) | Chuẩn bị dataset, distill student và đánh giá |
| 6 | [Bàn giao và bảo trì](ban_giao.md) | File chuyển riêng, lỗi thường gặp và giới hạn hiện tại |
| Tra cứu | [Thuật ngữ](thuat_ngu.md) | Ý nghĩa DMRS, SRS, NMSE, ONNX, parity… |

Người vận hành đọc 1–3 rồi phần xử lý lỗi ở 6. Người phát triển đọc thêm 4–5
và source theo bảng trong tổng quan. Người đánh giá đọc thêm các báo cáo bên
dưới, chú ý ngày đo, model và phạm vi kiểm chứng.

## Tài liệu chuyên sâu

### Model và dữ liệu

| Tài liệu | Nội dung và cách dùng |
| --- | --- |
| [Fine-tune optional-SRS teacher](best_optional_srs_finetune.md) | Teacher mới, kết quả và chứng cứ ngày 19/10 |
| [Distillation optional-SRS student](optional_srs_student_distillation.md) | Student mới, tiêu chí 1%, giới hạn nhóm SNR thấp |

### Chạy CPU

| Tài liệu | Nội dung và cách dùng |
| --- | --- |
| [Executor AVX2 được giữ](student_fast_cpu.md) | Rx=1/K=300, build và kết quả đo lịch sử |

### Đo đạc phương án tối ưu CPU mới nhất

[Đo đạc CPU](thu_nghiem_cpu.md) lưu số đo xác nhận executor AVX2 được giữ,
so sánh host và kiểm chứng độ đúng. Hướng dẫn chạy hiện tại nằm trong
[executor và runtime CPU](student_fast_cpu.md).
Tái lập có thể cần model/DLL ngoài Git; không cộng phần trăm giữa các lượt đo.

## Hướng dẫn hiện tại và chứng cứ lịch sử

- Bộ tài liệu ở bảng đầu mô tả source hiện tại và điều kiện chạy.
- Ngày đo, số test pass và tốc độ trong báo cáo cũ thuộc lần ghi nhận đó;
  chúng không chứng minh máy nhận bàn giao đã kiểm thử tương tự.
- `docs/experiments/` chứa một phần chứng cứ được Git quản lý; kết quả ở
  `artifacts/results/` cần chuyển riêng.
- `AGENTS.md` là quy tắc sửa code; `.agents/skills/` lưu các skill và bài học đã xác minh;
  `SKILL.md` ở gốc là mục lục tương thích.
  Đây không phải điểm bắt đầu của người vận hành.
