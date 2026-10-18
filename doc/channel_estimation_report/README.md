# AI cho Channel Estimation

Báo cáo khoa học bằng tiếng Việt, cập nhật theo repository đã kiểm tra ngày 3 tháng 10 năm 2026. Các số liệu thực nghiệm được bảo toàn. Phần lý thuyết và hướng nghiên cứu được cập nhật theo ba nhận xét PDF mới nhất. Tiêu đề nguyên bản của tài liệu tham khảo được giữ để tra cứu chính xác.

## Cấu trúc thư mục

```text
channel_estimation_report/
├── main.tex
├── main.pdf
├── references.bib
├── sections/
│   ├── 00_theory.tex
│   ├── 01_implementation.tex
│   ├── 02_results.tex
│   └── 03_future_parameters.tex
├── figures/
│   ├── residual_theory.tex
│   ├── pipeline.tex
│   ├── runtime_tradeoff.tex
│   └── pusch_nmse.tex
├── evidence/
│   ├── torch_vs_onnx_fp32.json
│   ├── openvino_best_vs_student_full1200.json
│   ├── student_fullgrid.json
│   └── pusch_acceptance_summary.csv
├── preview.tex
├── build_preview.py
└── README.md
```

## Biên dịch dự án nhiều tệp

Mở `main.tex` trong VS Code với LaTeX Workshop, Overleaf hoặc môi trường TeX Live/MiKTeX. Chọn **XeLaTeX** (cũng có thể dùng LuaLaTeX), không chọn pdfLaTeX. Thực hiện từ thư mục này:

```text
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Có thể thay bằng `latexmk -xelatex main.tex`. Chạy thêm XeLaTeX nếu nhật ký yêu cầu cập nhật tham chiếu sau thay đổi bố cục.

`fontspec` chọn Times New Roman khi font đã cài. Nếu thiếu, mã nguồn dùng TeX Gyre Termes tương thích Times; font thay thế này không phải Times New Roman. Khi cần Times New Roman trên Overleaf, cung cấp các tệp font có quyền sử dụng hợp lệ và cấu hình đường dẫn trong `fontspec`. Nội dung tiếng Việt yêu cầu font Unicode và XeLaTeX/LuaLaTeX.

Các gói dùng trong dự án là geometry, fontspec, amsmath, amssymb, graphicx, booktabs, tabularx, array, tikz, pgfplots, listings, cite, xcolor, hyperref và kiểu BibTeX IEEEtran. Các hình đều là đồ họa LaTeX tự chứa, không yêu cầu ảnh ngoài. Có thể đặt ảnh bổ sung trong `figures/` và chèn bằng `\includegraphics`.

Mục **Cơ sở lý thuyết** trình bày kiến thức chung về mạng truyền thẳng, CNN, ReLU/SiLU, residual, tích chập tách, BN/GN, FiLM, chưng cất và lượng tử hóa. Công thức và nguyên lý được dẫn từ sách Bishop, Goodfellow và các bài báo gốc; không đưa số liệu hay cấu hình thí nghiệm vào mục này. Mục lục, danh mục hình/bảng, chú thích, nhãn đồ thị và nội dung chính được Việt hóa. Phần tóm tắt (abstract) đã được bỏ theo yêu cầu. Tên mô hình teacher/student được giữ như thuật ngữ kỹ thuật. Công thức, tên tệp, lệnh thực thi và khóa trích dẫn không đổi.

## Bản xem trước trong editor

`preview.tex` mở rộng các tệp mục/hình và nhúng danh mục tham khảo đánh số để editor tích hợp có thể đọc một tệp duy nhất. **`main.tex` cùng `references.bib` là dự án chính thức sử dụng IEEE BibTeX**. Chỉnh sửa các tệp thành phần, sau đó tạo lại bản xem trước bằng `python build_preview.py`.

Bản tiếng Việt đã biên dịch thành công bằng MiKTeX 25.12, XeLaTeX và IEEEtran theo recipe của VS Code. PDF cuối gồm 15 trang A4, sử dụng Times New Roman; đã kiểm tra hình ảnh của toàn bộ 15 trang. Nhật ký LaTeX cuối không có cảnh báo thiếu ký tự, tham chiếu/trích dẫn chưa xác định hoặc tràn dòng. Các bảng benchmark và tọa độ đồ thị vẫn giữ nguyên. Các trích dẫn mới dùng BibTeX IEEEtran và mọi nhãn/tham chiếu đều được kiểm tra. Lỗi truy cập trước đây là giới hạn của phiên chạy đối với thư mục người dùng MiKTeX. Trình biên dịch tích hợp Codex chưa hoạt động trên máy này; PDF sử dụng bộ LaTeX cục bộ đã cài.

## Nguồn và cách diễn giải số liệu

`evidence/` lưu bản sao chính xác các báo cáo JSON/CSV gốc dùng cho nội dung định lượng. Chú thích nguồn của bảng trỏ tới đường dẫn ban đầu trong repository. Không chạy lại benchmark khi dịch tài liệu và không bổ sung số liệu giả định.

Các thí nghiệm phải được trình bày riêng:

- PyTorch–ONNX: teacher, cửa sổ 300 sóng mang con, chồng lấn 48, batch thông lượng 64.
- OpenVINO: teacher/student, một lần gọi trên toàn bộ 1.200 sóng mang con, batch thông lượng 32.
- PUSCH: bộ thu có dữ liệu tải, thử nghiệm theo cặp, ba lần thử mỗi điều kiện; thời gian gồm giao tiếp MATLAB/Python.

Dung lượng checkpoint teacher khác nhau giữa các thí nghiệm; mã băm và lịch sử chưa đủ chứng minh cùng trọng số. Dung lượng được báo cáo là giá trị lịch sử trong tệp kết quả, không phải phép đo lại các tệp mô hình hiện tại. Báo cáo nêu rõ những phép so sánh theo cùng quy trình chưa có và nguồn gốc huấn luyện chưa được xác minh.

Đồ thị NMSE sử dụng `NMSELinearMeanDb`, không dùng `NMSEMeanDb`. Tăng tốc student đi kèm suy giảm NMSE 1,6443 dB, chưa đạt mục tiêu ứng viên 0,1 dB.

Tài liệu tham khảo gồm các phiên bản cố định của đặc tả 3GPP/ETSI, tài liệu MathWorks, bài báo IEEE Wireless Communications Letters, công trình chưng cất tri thức gốc, tài liệu ONNX Runtime và OpenVINO. Không khẳng định các phiên bản đặc tả là mới nhất hoặc thuộc cùng một Release; cần cố định Release LTE mục tiêu trước nghiên cứu conformance.

## Cập nhật theo nhận xét PDF

- Xóa toàn bộ đoạn được đánh dấu về phép quét đầy đủ, nguồn gốc checkpoint, yêu cầu công bố và lỗi tiến trình native ở cuối phần kết quả.
- Thay phần hướng phát triển bộ cân bằng bằng nghiên cứu ước lượng tham số, ghi rõ **đang trong giai đoạn nghiên cứu (in progress)**. Các tham số ứng viên và hàm mất mát chỉ là đề xuất, chưa khẳng định triển khai hoặc kết quả.
- Bổ sung cơ sở lý thuyết với công thức, hình khối residual và 18 tài liệu tham khảo cho toàn báo cáo. Không khôi phục abstract.
