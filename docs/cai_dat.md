# Cài đặt môi trường

## Chọn mức cài đặt

| Công việc | Cần có |
| --- | --- |
| Inference optional-SRS Python | Python, NumPy, ONNX Runtime, model ONNX |
| Train/đánh giá checkpoint | Thêm PyTorch, h5py, tqdm, dataset |
| Xuất/chỉnh ONNX | Thêm onnx; một số công cụ export cần onnxscript |
| Bundle AVX2 có sẵn | Đúng CPU/runtime mà bundle đã xác minh |
| Build bundle AVX2 | Visual C++ x64, header ORT API20, model, môi trường Python |

Không có lockfile chung hoặc trình cài cho toàn project. Cài theo chức năng rồi
lưu phiên bản thực tế. Không nâng ORT rồi dùng lại bundle native cũ khi chưa
xác minh lại.

## Tạo môi trường Python

Mở PowerShell ở gốc project. Ví dụ dùng Python 3.12, cùng dòng phiên bản môi
trường được kiểm tra khi lập tài liệu:

```powershell
python --version
# Chỉ tạo nếu chưa có .venv.
python -m venv .venv
& .venv/Scripts/python.exe -m pip install numpy onnxruntime
$env:PYTHONPATH = 'src'
& .venv/Scripts/python.exe -c "import numpy, onnxruntime; print(numpy.__version__, onnxruntime.__version__)"
```

Gọi `.venv/Scripts/python.exe` để tránh nhầm Python và không cần activate.
`PYTHONPATH` chỉ có hiệu lực trong cửa sổ hiện tại; đặt lại khi mở terminal mới.
Một số script tự thêm `src`, nhưng nên giữ thiết lập này cho các lệnh tài liệu.

Cho train, đánh giá và công cụ export/plot:

```powershell
& .venv/Scripts/python.exe -m pip install -r requirements-equalizer.txt
& .venv/Scripts/python.exe -m pip install onnx onnxscript scipy matplotlib
```

Requirements cũ chứa `torch`, `numpy`, `h5py`, `tqdm`, `tensorboard`, chưa đủ
dependency inference/export/plot. OpenVINO và `onnxsim` chỉ cần cho thí nghiệm
dùng chúng. CUDA cần bản PyTorch/driver phù hợp; kiểm tra
`torch.cuda.is_available()` trước khi dùng `--device cuda`.

## Nhận model và dữ liệu

Đường dẫn tính từ gốc repo:

```text
artifacts/models/
  best_optional_student.onnx             # ví dụ inference CPU mới
  best_optional_student.pt               # tiếp tục train student mới
  best_optional_srs.pt / .onnx            # teacher optional-SRS
  student_cpu/                           # bundle tối ưu, nếu có
data/                                   # shard HDF5 đã nhận
```

Kiểm tra model đã nhận và đối chiếu SHA-256 trong [danh sách bàn giao](ban_giao.md):

```powershell
Test-Path artifacts/models/best_optional_student.onnx
Get-FileHash artifacts/models/best_optional_student.onnx -Algorithm SHA256
Get-Content configs/dmrs_srs_history_v3.json
```

Đổi model cần xác minh lại contract, parity và bundle tối ưu tương ứng.

## Tối ưu native là bước tùy chọn

Inference dynamic không cần compiler/DLL riêng. Chỉ build sau khi ví dụ cơ bản
chạy được và đã nhận đủ dependency ngoài Git. Script
`src/deployment/build_optional_student_cpu.cmd` hiện cố định:

- Visual Studio: `C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`.
- Header ORT API20: `artifacts/results/film_avx2_model/sdk`.
- Python: `.venv/Scripts/python.exe`.

Repo không tự tải header. Chuẩn bị header/runtime phù hợp và đối chiếu đường
dẫn compiler trước build. Xem [luồng CPU](student_fast_cpu.md) và
[executor](student_fast_cpu.md).

## Môi trường local đọc ngày 29/10/2026

Python 3.12.10, NumPy 1.26.4, PyTorch 2.12.1, h5py 3.16.0,
onnx 1.23.0, ONNX Runtime 1.30.0, SciPy 1.17.1, Matplotlib 3.11.2,
tqdm 4.70.1; có OpenVINO 2024.3.0. Không tìm thấy package `tensorboard`.
Đây là phiên bản đã cài, không phải lockfile hay xác nhận mọi tổ hợp đã kiểm thử.

Tiếp theo: [hướng dẫn chạy](huong_dan_chay.md).
