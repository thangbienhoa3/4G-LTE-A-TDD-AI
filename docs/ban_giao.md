# Bàn giao, bảo trì và xử lý lỗi

Mốc source: Git `76d5902`, 29/10/2026. Đây là danh sách kiểm tra gói thực tế,
không mặc nhiên coi mọi mục đã hoàn tất vì tài liệu có nhắc đến.

## 1. Danh sách bàn giao

| Nhóm | Cần chuyển / ghi nhận | Người nhận kiểm tra |
| --- | --- | --- |
| Source | Repo, commit/branch và thay đổi chưa commit nếu có | `git status --short`, `git log -1` |
| Tài liệu | README và toàn bộ `docs/` | [Thứ tự đọc](README.md) |
| Model inference | ONNX đúng luồng, contract, SHA-256 | Hash, tên/type/shape, ví dụ CPU |
| Checkpoint train | `.pt`, config, teacher/initialization, cách chọn best | Loader đúng họ model |
| Dataset | HDF5, manifest, generator/config, seed/split, nơi lưu có quyền truy cập | Verify manifest, sanity checker |
| Bundle CPU nếu dùng | Static/fused/fast ONNX, DLL, manifest cùng bộ | Route, CPU/ORT, hash và parity máy đích |
| Native dependency | Compiler, header ORT API20, runtime đã dùng | Build ở máy nhận |
| Kết quả | JSON/CSV/MAT/NPZ, hình, log, phiên bản, biên đo | Tái chạy nhỏ, đối chiếu metric |
| Test | Python suite lịch sử cần nhận riêng nếu còn | Kiểm tra file thực có trước chạy |
| Đầu mối | Người phụ trách source/model/dữ liệu/môi trường, nơi backup | Điền theo phân công công ty |

Git bỏ qua `data/`, `matlab/data/`, `artifacts/models/`, `artifacts/results/`,
ZIP, DLL, output build. Clone thành công chưa đủ để nhận đủ sản phẩm. Không
đưa token, URL tải tạm hay mật khẩu vào tài liệu/gói source.

## 2. Nghiệm thu trên máy nhận

Hash ONNX đã đọc từ máy local ngày 29/10/2026, để đối chiếu gói hiện có:

| File trong `artifacts/models/` | SHA-256 |
| --- | --- |
| `best_optional_srs.onnx` | `7ea36448e173c0971ae2c9efe69ee46fa6789fcfc0ef566367b9106c100d0a20` |
| `best_optional_student.onnx` | `7c3ff6b3869dd73babf34662515b82b76fc0b8ca4e5eb718463885585699c264` |

Nếu chọn model khác khi bàn giao, cập nhật hash và báo cáo xác minh tương ứng.

1. Ghi commit, OS, CPU, Python, ORT, PyTorch, MATLAB/toolbox nếu dùng.
2. Đối chiếu danh sách file và SHA-256 bên giao cung cấp.
3. Chạy ví dụ CPU có/thiếu SRS trong [cách chạy](huong_dan_chay.md).
4. Nếu dùng native bundle, kiểm tra route và parity với dynamic; fallback chạy
   được chưa đủ để xác nhận nhánh tối ưu đang hoạt động.
5. Đánh giá student/teacher trên dataset đã audit, lưu output riêng.
6. Nếu train, verify dataset và thử loader trước run dài.
7. Lưu log, artifact và phần chưa xác minh vào biên bản bàn giao.

Lưu môi trường sau khi cài thành công:

```powershell
New-Item -ItemType Directory -Force artifacts/results/handover
& .venv/Scripts/python.exe -m pip freeze > artifacts/results/handover/pip-freeze.txt
git rev-parse HEAD > artifacts/results/handover/source-commit.txt
Get-FileHash artifacts/models/best_optional_student.onnx -Algorithm SHA256
```

## 3. Lỗi thường gặp

| Hiện tượng | Kiểm tra và xử lý |
| --- | --- |
| `No module named estimation/deployment/data` | Chạy gốc repo, đặt `$env:PYTHONPATH='src'`, dùng đúng `.venv` |
| Không tìm thấy model/HDF5 | Nhận artifact ngoài Git, kiểm tra path và dấu nháy wildcard |
| Lỗi SHA-256 PUSCH | Model/contract cùng gói; không thay hash để ép chạy |
| Sai shape/số input | Kiểm tra contract optional-SRS và đúng thứ tự trục |
| `Expected complex64` | Đúng dtype/shape quan sát vật lý, không truyền raw IQ |
| NaN/Inf hoặc mask lỗi | Kiểm tra cả ô mask, noise không âm, mask 0/1 |
| Output đổi sau lần gọi mới | Copy trước khi tái sử dụng workspace |
| Không vào AVX2 | Đọc mode/reason và `entry.session`, kiểm tra manifest/CPU/ORT, build lại máy đích |
| `.cmd` không thấy compiler/header | Script cố định đường dẫn local; chuẩn bị đúng toolchain/SDK |
| MATLAB đã load Python khác | Restart, chọn đúng Python `OutOfProcess` qua `Python` |
| Output đã có `results.mat` | Chọn output mới |
| CUDA hết RAM | Giảm batch/worker, kiểm tra device; không đổi ngữ nghĩa dữ liệu để né lỗi |
| Waveform unaudited source/config | Nhận đúng dataset audit; đổi generator cần đánh giá/version adapter |
| Test Python không tìm được module | `tests/` không có trong Git; nhận lại suite hoặc khôi phục revision có chứng cứ |

## 4. Kiểm thử và giới hạn

Không có `tests/` Python và `matlab/test_pusch_benchmark.m` trong Git hiện tại.
Số test pass báo cáo cũ là chứng cứ lịch sử, không phải suite sẵn chạy ở đây.
Chưa có cấu hình formatter/linter/type checker/CI chung được Git quản lý.

Optional-SRS được đánh giá chính trên waveform 25 PRB mô phỏng đã được xem
trong thí nghiệm trước. Noise/Doppler lấy từ simulator, thiếu SRS mô phỏng
bằng mask. Chưa là chứng cứ OTA, MIMO hay accuracy đa allocation. Executor
bảo toàn output student, không sửa hạn chế chất lượng student.

Giữ lineage teacher/student và đo lại latency đúng CPU/runtime, biên xử lý
của công ty.

## 5. Cập nhật sau bàn giao

- Sửa source thì cập nhật hướng dẫn/lệnh và giới hạn liên quan.
- Thay model thì giữ hash, contract, tập đánh giá và lý do chọn.
- Đổi ORT/CPU/weights thì tạo lại bundle native và kiểm tra parity.
- Giữ báo cáo theo ngày; kết quả mới dùng output riêng.
- Đọc `AGENTS.md`, skill và bài học phù hợp trong `.agents/skills/`; chỉ thêm bài học đã xác minh.



## Biên bản kiểm tra tài liệu ngày 29/10/2026

Source đối chiếu ban đầu: HEAD `76d5902`. Các kiểm tra dưới đây được ghi nhận
khi lập tài liệu. Sau khi loại model cũ, builder Colab đã được cập nhật để
chỉ đóng gói teacher optional-SRS; model hiện tại và dữ liệu được giữ nguyên.

### Những kiểm tra đã thực hiện

| Kiểm tra | Kết quả và phạm vi |
| --- | --- |
| Ví dụ CPU trong `huong_dan_chay.md` | Trích nguyên code từ tài liệu và chạy: có/thiếu SRS đều trả `complex64 [1,1,300,14]`, hữu hạn; route local `static_avx2_executor_bound` |
| Nhánh tối ưu so dynamic | Sáu case tổng hợp: `(R,K)=(1,300),(1,600),(2,72)` × có/thiếu SRS; output vật lý khớp chính xác từng phần tử trong lần kiểm tra này |
| CLI optional-SRS | Các CLI liên quan chạy `--help` thành công trong đợt kiểm tra ban đầu |
| Liên kết Markdown | Trước đợt gộp file: 39 tài liệu, 134 target local hợp lệ; fence, encoding và số cột bảng đều qua kiểm tra |
| Số đo trong tài liệu CPU dịch lại | Giữ bảng số liệu cũ, đối chiếu lại các ô số với Git trước sửa |
| Thay đổi Git | Kiểm tra whitespace bằng `git diff --check`; chỉ có Markdown trong danh sách thay đổi |

Các kiểm tra CLI đã ghi nhận cho luồng hiện tại gồm `distill_optional_srs.py`,
`finetune_best_optional.py` và `deployment.prepare_optional_student`.
Đây là kiểm tra giao diện, không thay thế một run huấn luyện đầy đủ.

Inference optional-SRS
sử dụng bundle local có sẵn; không build lại bundle hoặc đo tốc độ mới trong
đợt này. Hash các model được ghi tại [bàn giao](ban_giao.md).

### Phần chưa chạy lại

- Không train/fine-tune/distill hoặc chạy lại notebook Colab.
- Không đánh giá accuracy toàn bộ dataset hoặc benchmark latency mới.
- Không cài lại dependency trong môi trường sạch, không xác nhận các phiên bản khác.
- Không có suite Python `tests/` và test MATLAB lịch sử trong Git để chạy lại.

Số test pass/tốc độ trong báo cáo cũ giữ ngày đo gốc. Khi nghiệm thu ở máy
nhận, thực hiện lại [trình tự bàn giao](ban_giao.md) với đúng artifact và môi trường.

### Kiểm tra sau khi loại model cũ

Bundle distillation đã build và kiểm tra nội dung thành công với riêng
`best_optional_srs.pt/.onnx`. Lệnh builder không có `--distillation` báo rõ
luồng cũ đã ngừng hỗ trợ. Inference CPU có/thiếu SRS vẫn chạy thành công qua
`static_avx2_executor_bound`. ZIP kiểm tra được xóa sau khi xác minh.
