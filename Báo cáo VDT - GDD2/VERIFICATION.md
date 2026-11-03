# Cập nhật kết quả và đánh giá — 03/11/2026

- Nguồn mới: `artifacts/results/optional_srs_lte_full_20261101/report.json`,
  `samples.csv`, `accuracy.csv` và `matlab/data/lte_benchmark/benchmark_plan.json`.
  Lựa chọn dựa trên command của lượt full không giới hạn row, manifest hoàn tất,
  cấu hình 15 scenario/36 điểm SNR/100 mẫu và hash dữ liệu/model; không dựa
  riêng vào thời gian sửa file. Các lượt student distillation, confirmation và
  sweep shape được kiểm tra để phân biệt dữ liệu thật với input tổng hợp,
  phép đo ổn định với screen ngắn và phạm vi tính giờ.
- Đã chạy `tools/verify_results.py`: SHA-256 khớp cả 120 shard và hai ONNX;
  inventory manifest khớp, tổng 54.000 mẫu. Kiểm tra 108.000 bản ghi không
  trùng định danh trong mỗi chế độ; tính lại 3.240 điểm accuracy và đối chiếu
  cả CSV lẫn JSON, mỗi điểm 100 mẫu. Kiểm tra lại phân vị của 60 nhóm thời
  gian từ raw calls, rồi tính phân vị gộp 1.200 lời gọi cho mỗi model/mode.
- NMSE gộp LS/teacher/student: có SRS −3,3253/−16,8560/−17,0824 dB;
  thiếu SRS −3,3253/−16,5404/−16,6831 dB. Student giảm lỗi tuyến tính
  5,080%/3,231% nhưng có 3/15 và 5/15 scenario tương ứng tăng lỗi quá 1%.
  Tại SNR −5 dB, thiếu SRS, mức tăng lỗi là 1,346% trên 1.500 mẫu.
- Số liệu 25 PRB được giữ: đối chiếu mean NMSE trong test JSON với 1.200
  lỗi từng mẫu trong `distill_final_test_errors.npz` (150 seed), kiểm tra
  hash student trùng mô hình benchmark mới. Kiểm tra p50/p95 confirmation
  từ 896 thời gian thô mỗi cấu hình/chế độ. Khoảng tin cậy bootstrap cũ được
  giữ từ JSON nguồn, không tính lại trong lượt này.
- Một hình tổng hợp hai chế độ theo SNR thay hình 25 PRB trùng bảng;
  bảng nhóm khó giữ cả cải thiện EPA và suy giảm ETU/EVA. Không chèn 60
  đồ thị của run. Nêu rõ LS chỉ có DMRS, noise/Doppler của mạng là oracle,
  tuổi SRS 1 ms, cùng seed qua SNR và lưu ý CP/đích đường chéo của ETU.
- Thời gian 100 PRB là prepare + ORT + restore trên mảng vật lý trong Python,
  route `dynamic_bound`, 240 mẫu nguồn được đo; 25 PRB là ORT-only của
  executor. Không suy tốc độ theo băng thông từ hai phép đo này.
- PDF cuối 41 trang; builder XeLaTeX hội tụ hai lượt, không warning/bad box/
  thiếu ký tự. Đã render và kiểm tra trực quan trang PDF 2–5 và 33–39;
  bảng, nhãn tham chiếu và hình tổng hợp đọc được, không chồng/cắt nội dung.
  Hình tổng hợp được kiểm tra riêng ở độ phân giải 1.500 pixel theo chiều dài.
- Hồ sơ đầy đủ: `evidence/lte_results_verification.json` lưu nguồn và hash,
  số liệu gộp, từng scenario/SNR và kết quả kiểm tra. Không huấn luyện lại,
  chạy lại toàn bộ inference hoặc đo lại latency. Chưa bổ sung CI theo seed
  cho benchmark 100 PRB, BLER, dữ liệu vô tuyến thực hay timing toàn receiver.

Các ghi chép dưới đây thuộc các lượt trước, giữ để đối chiếu lịch sử.

# Cập nhật loss và backpropagation — 03/11/2026

- Đối chiếu `sample_nmse`, `nmse`, `regression_distillation_loss`, vòng lặp
  teacher/student và nhật ký hai lượt student đã chọn. Không sửa mã huấn luyện,
  trọng số hoặc kết quả đo.
- Bổ sung lý thuyết quy tắc dây chuyền, residual gradient và vai trò AdamW;
  định nghĩa loss truth/KD, đơn vị chuẩn hóa, giảm chiều và ngưỡng mẫu số.
- Sửa các phần tóm tắt, mở đầu, phương pháp, kiến trúc, suy luận, công thức
  đánh giá và kết luận cho thống nhất. Lượt tiếp tục student che SRS 75% và
  dùng KD 0.3 -> 0.06; lượt đầu dùng 50% và 1 -> 0.2.
- Hai hình vector kèm draw.io và hàm tái tạo: `backprop_scalar_example`,
  `training_backpropagation`. Kiểm tra không có đường nối xuyên nhãn/khối.
- `tools/verify_training_math.py`: sáu ca R=1/2, năng lượng thường/gần 0/bằng 0
  khớp công thức và gradient; kiểm tra sai phân trung tâm, teacher không nhận
  gradient, ví dụ vô hướng và lịch KD thực nghiệm. Kết quả lưu ở
  `evidence/training_loss_verification.json`.
- PDF cuối 38 trang; XeLaTeX hội tụ hai lượt, không warning/bad box/thiếu ký tự.
  Đã kiểm tra trang tóm tắt, lý thuyết, ví dụ, loss, hình huấn luyện và cấu hình.
- Writing skill có reference `training-loss-backpropagation.md`; kiểm tra
  frontmatter và tất cả liên kết reference. `quick_validate.py` đã gọi nhưng
  không chạy được vì môi trường thiếu PyYAML; không ghi nhận validator đạt.

Các ghi chép dưới đây thuộc các lượt trước, giữ để đối chiếu lịch sử.

# Kiểm chứng bàn giao — 27/10/2026

## Bản sau sáu góp ý PDF

- PDF cuối: 25 trang, XeLaTeX hội tụ hai lượt, không warning/bad box/thiếu ký tự.
- Tách ba phần: lý thuyết; phương pháp và triển khai; kết quả và đánh giá.
- Bỏ mục chắt lọc tri thức và tham khảo tương ứng; còn tám bài tạp chí.
- Lý thuyết không còn cấu hình mạng cụ thể; cấu hình, tensor, baseline và tối ưu
  được chuyển sang phần phương pháp/triển khai.
- Ba nguồn draw.io XML và PDF vector cùng tọa độ: lưới tài nguyên, tổng quan
  teacher/student, residual block. Đã kiểm tra XML và render hình/PDF.
- Lưới có 14 symbol, 12 SC, 24 RE DMRS ở hai symbol 3 và 10. Caption giới hạn
  ở PUSCH normal CP không bị rút ngắn bởi SRS.
- Hình tổng quan ở trang 13, residual ở trang 14, FlexRAN ở trang 24.
- Dữ liệu được mô tả theo cách tổ chức tensor; không tạo kết quả hay thay đổi
  trạng thái kiểm chứng. Các hạn chế dữ liệu còn ở phần nhận xét.
- Hướng đi tiếp là kết nối sau LS, trước cân bằng kênh trong FlexRAN; kiểm tra
  layout/scale/context, chạy đối chiếu và fallback, đo p95/p99 và BLER.
- Đã rà toàn bộ bản render, kiểm tra riêng mục lục, hai trang sơ đồ và kết luận.

Các ghi chép bên dưới thuộc các lượt biên tập trước, giữ để đối chiếu lịch sử.


Lần biên tập mới nhất đã bỏ phiên bản Git, tên file/class/module, đường dẫn,
cấu hình build và chi tiết quản lý nội bộ khỏi nội dung PDF. Các mô tả được
viết lại theo kiến trúc, thuật toán và phương pháp thực nghiệm. Giữ số liệu,
điều kiện đo và giới hạn diễn giải. PDF vẫn 23 trang; build hội tụ hai lượt,
không warning hoặc bad box. Đã render và rà lại toàn bộ bố cục. Các ghi chép
đối chiếu kỹ thuật bên dưới là hồ sơ kiểm chứng riêng, không đưa vào báo cáo.

- PDF: `main.pdf`, 23 trang A4, gồm bìa, tóm tắt, mục lục, thuật ngữ,
  nội dung và tài liệu tham khảo.
- XeLaTeX MiKTeX 25.12 trên máy hiện tại: build hội tụ hai lượt.
- Log cuối: không LaTeX/Package/Class Warning, không Overfull/Underfull,
  không Missing character; không thông báo major issue từ runtime.
- Builder toàn cục tại `%APPDATA%/Code/User/build-latex-verified.ps1` đã
  được chạy trực tiếp trên báo cáo và trên fixture BibTeX độc lập.
- Fixture BibTeX hội tụ ba lượt, không warning. Nhánh Biber chưa được thử.
- PDF đã render toàn bộ để rà bố cục; kiểm tra riêng bảng tensor, đồ thị,
  bảng latency và trang kết luận ở độ phân giải cao hơn. Không còn nhãn
  chồng nhau trên đồ thị.
- Đối chiếu công thức baseline với `history_channel_model.py`: alpha được
  chặn về [0,1], giữ DMRS gần nhất ngoài đoạn hai pilot.
- Bổ sung ba phần: lý thuyết các lớp; kiến trúc teacher/student; SIMD/AVX2.
  Mã nguồn đối chiếu tại Git HEAD `611a1f0`. Đã nạp trực tiếp hai checkpoint:
  teacher 21.756 tham số; student 20.092, `normalization=flat`, `context_hidden=0`.
  Stem/head và cấu trúc block khớp mô tả, không chạy inference hay train mới.
- Đã đối chiếu C++ executor: pointwise chính vẫn dùng ORT; depthwise và
  residual-FiLM dùng multiply/add riêng; FMA tường minh ở phép chiếu FiLM.
  Bản ghi SHA256 mã nguồn và kiến trúc ở `evidence/architecture_audit.json`.
- Danh mục gồm chín bài tạp chí, không còn mục tham khảo nội bộ/website/
  arXiv/hội nghị/tiêu chuẩn. Mọi khóa citation đều được định nghĩa.
  Người dùng chấp thuận dùng công trình đã biết và ghi rõ chưa đối chiếu bản gốc.
  Không truy cập Internet trong lần cập nhật. Chưa xác minh lại thư mục hay
  nội dung bằng bản gốc; hạn chế này được ghi trong PDF và README.
- Mục lục đã thu về một trang, phần nhận xét/kết luận được ngắt trang rõ ràng.
  Các trang bổ sung và trang tham khảo đã render để rà soát.
- Các số liệu AI thuộc các lượt đã lưu; không chạy lại huấn luyện, đánh giá
  accuracy hay benchmark CPU trong quá trình soạn báo cáo.
- Bản sao cấu hình VS Code trước thay đổi:
  `%APPDATA%/Code/User/settings.before-vdt-20261027-094012.json`.
- Đã kiểm tra cập nhật MiKTeX và làm mới chẩn đoán. Không cài nâng cấp toàn bộ
  gói; không tắt cơ chế hiển thị warning để tạo kết quả sạch.

Giới hạn: trình preview LaTeX tích hợp trong Codex đã lỗi môi trường runtime.
PDF bàn giao được biên dịch và kiểm chứng bằng XeLaTeX cài trên máy, cũng là
compiler dùng trong recipe VS Code. Cấu hình recipe không thể bảo đảm mọi
tài liệu thêm sau này đều không phát sinh cảnh báo; builder sẽ báo khi gặp lỗi.

## Bản bổ sung hình tối ưu CPU

PDF 26 trang, build hai lượt không warning/bad box. Hai nguồn draw.io và PDF
vector mới đã kiểm tra XML, render và vị trí trong báo cáo: depthwise trang 17,
residual-FiLM trang 18. Đã bỏ mục nguyên tắc kiểm tra tính đúng, so sánh với
mạng lớn gốc và đoạn benchmark phụ trong nội dung LaTeX/PDF. Các dữ liệu nguồn
lịch sử được giữ nguyên. Giá trị 197,35 us được đối chiếu với 192 mẫu raw của
`hosts.json`: median = 197.35000000000002; đây là main_ort/no_srs của lượt host,
khác lượt confirmation 896 mẫu cho 190,80 us. Không thay đổi số đo gốc.
