# Báo cáo LaTeX: kiến trúc training 4G LTE

Tài liệu chính là `main.tex`. Mỗi chương được tách trong `sections/`, hình vẽ
TikZ nằm trong `figures/`, và cơ sở dữ liệu trích dẫn IEEE nằm trong
`references/references.bib`.

Chuỗi biên dịch đề xuất:

```text
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Tài liệu chỉ bao phủ LTE/E-UTRA; không bao gồm 5G NR.
