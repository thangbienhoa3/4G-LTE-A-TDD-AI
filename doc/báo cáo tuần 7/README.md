# Báo cáo tuần 7

Mở `main.tex` bằng VS Code và dùng XeLaTeX (MiKTeX). Không cần shell escape,
BibTeX, ảnh tải ngoài hoặc package Python để biên dịch báo cáo.

```powershell
xelatex -interaction=nonstopmode -halt-on-error -disable-installer main.tex
xelatex -interaction=nonstopmode -halt-on-error -disable-installer main.tex
```

Các phần nằm trong `sections/`, hình vector TikZ nằm trong `images/`, style
trong `style.tex`, tài liệu tham khảo trong `references.tex`. Báo cáo giới hạn
7 trang tính cả tài liệu tham khảo. Font sử dụng: Times New Roman, Arial,
Consolas có trên máy Windows đã kiểm tra biên dịch.

Số liệu V3 được trích từ các JSON trong `docs/experiments/`; không huấn luyện
lại hoặc đo lại inference trong lần viết tài liệu. Phần gate độ tin cậy và
tích hợp FlexRAN là đề xuất, không phải kết quả đã triển khai.
