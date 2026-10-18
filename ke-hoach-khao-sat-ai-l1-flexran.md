# Kế hoạch khảo sát AI trong L1 và build FlexRAN

## Công việc

Kiểm kê lớp, trọng số, shape, layout và precision. Xác định chức năng AI trong L1, nơi lấy dữ liệu và nơi dùng kết quả. Kiểm tra build FlexRAN hiện tại.

## Kết quả cần đạt

- Danh sách operator.
- Sơ đồ đầu vào/đầu ra.
- Điểm tích hợp dự kiến.
- Danh sách thiếu hụt mã nguồn, dữ liệu và máy thử.

## Cách thực hiện

Đây là công việc khảo sát mô hình AI và luồng xử lý L1 để đánh giá khả năng tích hợp vào FlexRAN. Thực hiện theo 5 bước dưới đây và ghi rõ phần đã xác minh, phần mới là dự kiến.

### 1. Thu thập đầu vào

Cần có:

- Mô hình AI: mã định nghĩa mạng, checkpoint trọng số hoặc file ONNX.
- Mã nguồn L1/FlexRAN và hướng dẫn build.
- Cấu hình build hiện tại, phiên bản/commit, log build gần nhất.
- Dữ liệu mẫu, mô tả tensor và kết quả tham chiếu.
- Thông tin máy thử: CPU, hệ điều hành, bộ tăng tốc nếu có, thiết bị hoặc bộ mô phỏng tín hiệu.

Nếu thiếu, vẫn khảo sát phần còn lại nhưng phải đưa mục thiếu vào danh sách thiếu hụt.

### 2. Kiểm kê mô hình AI

Đọc graph mô hình và, nếu chạy được, ghi lại tensor trong một lần inference. Xuất bảng:

| Lớp/operator | Shape đầu vào → đầu ra | Trọng số | Layout | Precision |
|---|---|---|---|---|
| Tên và loại operator | Kích thước từng tensor | Shape, số tham số, dung lượng | Thứ tự các chiều | FP32/FP16/INT8… |

Ngoài danh sách operator, cần ghi:

- Shape cố định hay động; batch size.
- Tiền xử lý và hậu xử lý nằm trong hay ngoài graph.
- Scale/zero-point nếu có lượng tử hóa.
- Operator tùy biến hoặc chưa được runtime mục tiêu hỗ trợ.

Layout phải xác minh từ mã và cách truy cập tensor; chỉ nhìn shape chưa đủ để kết luận.

### 3. Truy vết chức năng AI trong L1

Trước tiên xác định AI giải quyết việc gì, chẳng hạn ước lượng kênh, phát hiện tín hiệu hoặc một chức năng khác. Sau đó lần theo hai hướng:

- **Đầu vào:** dữ liệu được tạo ở hàm nào, tại giai đoạn nào, lưu trong buffer nào, có cần chuyển layout hoặc chuẩn hóa không?
- **Đầu ra:** kết quả được hàm nào sử dụng, thay thế hoặc bổ sung bước xử lý nào, yêu cầu về shape và precision là gì?

Sơ đồ cần đạt:

```text
Nguồn dữ liệu L1
    ↓
Buffer / tensor đầu vào
    ↓
Tiền xử lý: chọn dữ liệu, chuẩn hóa, đổi layout
    ↓
AI inference
    ↓
Hậu xử lý / đổi định dạng kết quả
    ↓
Khối L1 sử dụng kết quả
```

Mỗi khối nên gắn tên file, hàm và buffer thực tế. Đồng thời ghi nhịp gọi — theo slot, symbol hay sự kiện khác — quyền sở hữu buffer, thread chạy và thời hạn xử lý.

### 4. Kiểm tra build FlexRAN hiện tại

Build nguyên trạng trước khi thêm AI:

1. Ghi lại commit, cấu hình, compiler và các dependency.
2. Chạy đúng lệnh build của dự án, lưu log và mã thoát.
3. Xác nhận artifact được tạo.
4. Chạy bài kiểm tra hoặc ứng dụng mẫu sẵn có trên máy phù hợp.
5. Tách rõ lỗi build, lỗi môi trường và lỗi khi chạy.

Build thành công chưa chứng minh L1 chạy đúng hoặc đáp ứng thời gian xử lý. Nếu thiếu máy chạy, kết luận chỉ nên là “đã xác minh build; chưa xác minh runtime”.

### 5. Chốt điểm tích hợp và thiếu hụt

Với mỗi điểm tích hợp dự kiến, ghi:

| Nội dung | Cần xác định |
|---|---|
| Vị trí | File/hàm gọi inference |
| Đầu vào | Buffer nguồn, shape, layout, precision |
| Đầu ra | Buffer đích và hàm sử dụng |
| Thực thi | Runtime, thread, bộ nhớ và chi phí chuyển dữ liệu |
| Thời gian | Ngân sách xử lý và cách đo |
| Khi lỗi | Hành vi khi inference lỗi hoặc trễ |

Danh sách thiếu hụt cần có mục thiếu, ảnh hưởng và cách bổ sung, chia thành mã nguồn, dữ liệu và máy thử. Ví dụ: thiếu dữ liệu chuẩn khiến chưa đối chiếu được độ chính xác; thiếu máy mục tiêu khiến chưa đo được latency.

## Đóng gói kết quả

Kết quả cuối cùng gồm 4 tài liệu:

1. `operator_inventory.csv`: bảng kiểm kê operator và tensor.
2. Sơ đồ luồng dữ liệu: nguồn đầu vào, tiền xử lý, inference, hậu xử lý và nơi sử dụng kết quả.
3. Báo cáo build: môi trường, commit, lệnh build, log, artifact và kết quả chạy thử.
4. Bảng điểm tích hợp/thiếu hụt: vị trí dự kiến, yêu cầu kỹ thuật, bằng chứng xác minh và mục còn thiếu.

Bắt đầu bằng build nguyên trạng và chạy một inference mẫu, rồi dùng bằng chứng đó để truy vết vào L1.
