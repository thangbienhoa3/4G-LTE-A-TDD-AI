# Báo cáo VDT - GDD2

Cập nhật kết quả ngày 03/11/2026: phần III bổ sung benchmark LTE pilot-only
100 PRB của lượt `optional_srs_lte_full_20261101`, giữ riêng kết quả waveform
25 PRB và phép đo ORT-only của AVX2. Các bảng mới trình bày NMSE toàn tập,
các cấu hình cải thiện/suy giảm đáng chú ý và thời gian prepare + ORT + restore.
Một hình hai ô tổng hợp NMSE theo SNR thay cho hình 25 PRB trùng với bảng;
không đưa toàn bộ 60 đồ thị của lượt benchmark vào báo cáo. Tóm tắt, phạm vi
ở mở đầu, nhận xét và kết luận được chỉnh nhất quán với chứng cứ mới.

Chạy `../.venv/Scripts/python.exe tools/verify_results.py` từ thư mục báo cáo
để đối chiếu hash dữ liệu/model, tính lại NMSE, kiểm tra phân vị thời gian và
tái tạo `figures/lte_accuracy_summary.pdf`. Hồ sơ đối chiếu nằm ở
`evidence/lte_results_verification.json`, gồm đường dẫn và SHA-256 của dữ liệu
nguồn, kết quả gộp và từng cấu hình/SNR. Công cụ chỉ tính lại từ kết quả đã lưu,
không huấn luyện hoặc đo lại inference. Chi tiết kiểm tra ở `VERIFICATION.md`.

Cập nhật ngày 03/11/2026: bổ sung cơ sở loss/backpropagation và hai hình
`backprop_scalar_example.pdf`, `training_backpropagation.pdf` (có nguồn draw.io).
Mục phương pháp phân biệt teacher truth-only với student truth + KD, ghi lịch
KD và che SRS theo đúng lượt, tách loss khỏi validation và NMSE dB. Mở đầu,
tóm tắt, kiến trúc, triển khai và kết luận đã được chỉnh thống nhất. Công cụ
`tools/verify_training_math.py` đối chiếu công thức/gradient với mã nguồn; kết quả
ở `evidence/training_loss_verification.json`. Không huấn luyện lại hoặc thay số
liệu đo. Danh mục hiện có thêm nguồn nền tảng backpropagation (1986) và AdamW
(ICLR 2019); các ghi chú về số lượng tài liệu ở những đợt cũ bên dưới là lịch sử.

Cập nhật ngày 01/11/2026: mục kiến trúc giải thích cách đóng gói pilot
`[N,10,K,2] -> [N,14,K]`, bổ sung hình `figures/pilot_packing.pdf` và bảng
phân rã MAC/FLOP. Số MAC được kiểm tra bằng forward hook trên Conv/Linear
của hai cấu hình 32 kênh, bốn block tại B=R=1, K=300; kết quả lưu trong
`evidence/pilot_packing_mac_audit.json`. Đây là phép đếm, không phải đo tốc độ.
Để tái tạo riêng hình, import `pilot_packing()` từ `tools/create_plain_diagrams.py`
và gọi hàm này. Hàm tạo XML draw.io và PDF vector từ cùng tọa độ bằng ReportLab;
không sử dụng trình xuất PDF của ứng dụng draw.io. Sau khi kiểm tra báo cáo,
xóa bản `.drawio` trung gian mới theo yêu cầu, giữ PDF và hàm tái tạo.

Cập nhật kiến trúc và AVX2 theo Git HEAD `611a1f0` ngày 27/10/2026.
Các phần bổ sung nằm tại `sections/02a_network_layers.tex`,
`sections/02b_architectures.tex` và `sections/03a_avx2.tex`.
Danh mục tham khảo hiện chỉ gồm tám bài báo tạp chí, không dùng website,
blog, arXiv hay tài liệu nội bộ làm mục tham khảo. Theo lựa chọn của người dùng,
thông tin thư mục được dùng từ các công trình đã biết và **chưa đối chiếu bản gốc**;
không truy cập Internet trong lần cập nhật. Bản PDF ghi rõ giới hạn này.
Số liệu thực nghiệm project vẫn giữ trong `evidence/` để kiểm tra độc lập với
danh mục học thuật; các bài báo không được gán làm nguồn của kết quả project.

Mở **folder này** trong VS Code, rồi mở `main.tex`. Bản PDF ở `main.pdf`.
Nội dung tiếng Việt; số liệu lấy từ các lượt chạy đã lưu trong project.

## Các chỉnh sửa theo góp ý PDF

Báo cáo tách thành ba phần: cơ sở lý thuyết; phương pháp và triển khai;
kết quả và đánh giá. Phần chắt lọc tri thức nay được trình bày cùng loss student trong mục phương
pháp; mục hàm kích hoạt đã bỏ các nhận xét phi định lượng. Hướng phát triển tập trung vào tích hợp FlexRAN.
Đoạn dữ liệu mô tả việc tổ chức waveform thành tensor phù hợp mô hình;
không bổ sung tuyên bố kiểm chứng hoặc kết quả chưa được thực hiện.

Ba hình minh họa có nguồn draw.io chỉnh sửa được trong `figures/`:
`resource_grid.drawio`, `network_overview.drawio`, `residual_blocks.drawio`.
Các bản PDF vector tương ứng được chèn trực tiếp vào LaTeX. Hình dùng ô,
đường nối và chữ đen trên nền trắng. Có thể mở nguồn bằng draw.io để sửa
và xuất PDF lại. Công cụ tạo ban đầu nằm ở `tools/create_plain_diagrams.py`,
tạo XML draw.io và PDF từ cùng tọa độ; chạy lại sẽ ghi đè cả hai bản.
Danh mục tham khảo hiện có tám bài tạp chí sau khi bỏ mục chắt lọc.

## Chỉnh sửa

- `sections/`: từng phần nội dung, đánh số theo thứ tự đọc.
- `config/preamble.tex`: font, lề, cỡ chữ và định dạng dùng chung.
- `figures/`: sơ đồ và đồ thị bằng TikZ/PGFPlots, sửa được trực tiếp.
- `references/references.tex`: tài liệu tham khảo, dùng `thebibliography`.
- `evidence/`: bản chụp các nguồn số liệu và manifest SHA256 để đối chiếu.
- `tools/build-latex.ps1`: build nhiều lượt đến khi tham chiếu ổn định, kiểm tra log.
- `.vscode/settings.json`: recipe khi mở riêng folder báo cáo.

Không cần BibTeX cho báo cáo này. Recipe vẫn tự gọi BibTeX nếu tài liệu khác có
`bibdata` trong AUX, hoặc Biber nếu có BCF. Giữ hiện các cảnh báo thực sự; build
không được đánh dấu đạt nếu log cuối còn warning, bad box hoặc thiếu ký tự.
Thông báo tham chiếu chưa có ở lượt đầu được giải quyết bằng lượt tiếp theo.
Các dự án dùng makeindex/glossaries hoặc compiler khác cần recipe phù hợp riêng.

## Biên dịch

Máy hiện tại có MiKTeX, XeLaTeX và font Windows; `latexmk` thiếu Perl.
Không cần cài Perl để dùng recipe PowerShell đã cung cấp.

Trong VS Code cài extension LaTeX Workshop; chọn recipe **XeLaTeX (converge + verify)**
và dùng **Build LaTeX project** hoặc lưu file. Các file con có chỉ dẫn root.
Trong terminal tại folder báo cáo:

```powershell
pwsh -NoProfile -File tools/build-latex.ps1 -Document main.tex
```

Font chính Times New Roman, chữ nội dung 13 pt, Unicode, giãn dòng 1,15.
Font toán Latin Modern có kích thước co giãn để tránh font substitution ở 13 pt.
Times New Roman và Unicode được tham khảo từ Phụ lục I Nghị định 30/2020/NĐ-CP:
[văn bản chính thức](https://chinhphu.vn/default.aspx?docid=199378&pageid=27160).
Đây là lựa chọn trình bày cho báo cáo khoa học, không tuyên bố tuân thủ toàn bộ
thể thức văn bản hành chính hoặc một mẫu Viettel nội bộ chưa được cung cấp.

Các gói sử dụng: geometry, lmodern, fontspec, amsmath, amssymb, graphicx,
booktabs, tabularx, array, setspace, tikz, pgfplots và hyperref. Tất cả đã có trên
máy lúc kiểm tra. Dùng XeLaTeX để đọc trực tiếp tiếng Việt UTF-8.

## Cấu hình VS Code toàn cục

Script `tools/install-vscode-config.ps1` cập nhật recipe mặc định tại
`%APPDATA%/Code/User/settings.json`, giữ các recipe và thiết lập khác,
sao lưu settings trước khi thay đổi và chép builder cạnh settings.
Recipe cũ có thể chọn lại trong LaTeX Workshop. Không tắt cảnh báo để che lỗi.
Lần thiết lập này cũng đã kiểm tra cập nhật MiKTeX và làm mới chẩn đoán bằng
`initexmf --report`; không nâng cấp toàn bộ gói.

Cấu hình chung giúp tránh chạy BibTeX sai chỗ và thiếu lượt xử lý tham chiếu;
không thể bảo đảm mọi tài liệu viết thêm sẽ không có warning. Cảnh báo do nội dung,
font hoặc bảng mới cần được sửa ở chính nguồn LaTeX. Nếu đổi máy/CPU không cần
chạy lại thí nghiệm AI để biên dịch báo cáo, nhưng cần font và các gói nêu trên.

## Nguồn và phạm vi kết quả

Bảng waveform 25 PRB dùng 1.200 mẫu, 150 seed; benchmark pilot-only 100 PRB
dùng 54.000 mẫu nguồn, mỗi mẫu chấm hai chế độ SRS. Hai tập khác dạng tín hiệu,
allocation và phân bố điều kiện kênh, không so trực tiếp mức NMSE giữa hai tập.
Số liệu huấn luyện và CPU thuộc những lượt đã lưu, không phải phép đo mới khi
viết báo cáo. Không coi kiểm tra shape là kiểm chứng chất lượng đa băng thông;
không suy BLER hoặc thời gian thực toàn bộ bộ thu từ NMSE hay thời gian gọi
mạng riêng. Bản chụp nguồn cũ và hash nằm trong `evidence/manifest.json`;
nguồn benchmark mở rộng được ràng buộc bằng `evidence/lte_results_verification.json`.

Hai hình AVX2 bổ sung: `figures/depthwise_vector.drawio` và
`figures/residual_film_fusion.drawio`, kèm PDF vector để chèn vào LaTeX.
