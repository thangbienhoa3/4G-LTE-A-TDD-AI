# Luồng CPU chính cho optional-SRS student

Ngày tích hợp: 22/10/2026. Entry point là `deployment.optional_srs_ort.OptionalSrsOrt`.

Cập nhật cùng ngày trên branch `codex/student-avx2-max-speed`: luồng chính đã
chọn executor FP32 AVX2/FMA được xác minh cho Rx=1,K=300, p50 khoảng 191 µs
so với 346 µs của static + residual fusion trước đó. Output khớp model dynamic
trên đủ 1.200 row mỗi chế độ SRS. Xem [executor hiện tại](student_fast_cpu.md)
cho build, phạm vi, parity và benchmark. Các kết quả tích hợp đầu tiên phía
dưới là mốc lịch sử; static residual fusion tiếp tục là fallback.

```python
from deployment.optional_srs_ort import OptionalSrsOrt

runner = OptionalSrsOrt()  # artifacts/models/best_optional_student.onnx
entry = runner.workspace(receivers=1, subcarriers=300)
channel = entry.infer(h_dmrs, noise_dmrs, h_srs, mask, noise_srs, doppler_hz)
print(runner.optimization_mode)
```

`channel` dùng chung buffer của workspace: xử lý hoặc copy trước lần gọi tiếp theo.
Mỗi worker đồng thời cần runner riêng. Doppler có đơn vị Hz; input quan sát
complex64, noise là tổng phương sai phức sau chia pilot trong đơn vị vật lý.
Output là channel complex64 trong đơn vị vật lý, shape `[1,R,K,14]`.

## Các tối ưu kết hợp

- Model flat 32x4: gộp pilot vào feature planes, depthwise/pointwise Conv1D,
  BN/ReLU, FiLM; KD từ teacher với SRS dropout. BN được fold khi export.
- Mọi route dùng ORT CPU, FP32, ALL, sequential, intra/inter=1, spinning off.
- Workspace cấp phát trước, I/O binding và cache LRU theo `(Rx,K)`.
- Rx=1,K=300: ưu tiên executor hiện tại nếu bundle khớp CPU/runtime, nếu không
  dùng static model và bốn custom op residual/FiLM AVX2 trên Windows hỗ trợ.
  Executor dùng FMA có thứ tự rõ ràng cho projection FiLM để khớp native Gemm;
  residual/FiLM vẫn nhân rồi cộng riêng, không fast-math.
- CPU không hỗ trợ custom AVX2 Windows dùng static model chuẩn ORT.
- Rx/K khác dùng model dynamic gốc. Thiếu bundle dùng dynamic; bundle static
  không hợp lệ hoặc lỗi load session phát warning và dùng dynamic. Nếu chỉ
  executor không khớp hash/CPU/runtime build, giữ route static trước đó.

`runner.session` tiếp tục là session dynamic để giữ API cũ; session của workspace
mới là route thực thi đã chọn. `optimization_mode` mô tả route K=300 có sẵn,
không phải mọi workspace. `optimization_reason` giải thích trạng thái.
Dùng `OptionalSrsOrt(path, optimize_student=False)` để đối chiếu dynamic.
Truyền custom_op_libraries thủ công sẽ giữ hành vi cũ và không tự chọn bundle.

## Build và phân phối

Từ repository root trên Windows x64:

```powershell
.\src\deployment\build_optional_student_cpu.cmd
```

Script dùng VS18 Community, headers ORT API20 hiện có tại
`artifacts/results/film_avx2_model/sdk` và `.venv`; không tải dependency.
Script build residual DLL từ `src/benchmarks/student_residual_film.cpp` và executor
từ `src/deployment/student_fast_ops.cpp`, rồi chạy module production với parity gate:

```powershell
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m deployment.prepare_optional_student --library build/student_cpu/fusion.dll --fast-library build/student_fast/fast.dll
```

Phân phối model dynamic gốc cùng thư mục sibling `student_cpu/` gồm
`static.onnx`, `fused.onnx`, `fusion.dll`, `fast.onnx`, `fast.dll`, `manifest.json`. Thư mục artifacts/models
bị gitignore nên phải build hoặc đóng gói riêng trên máy triển khai. Manifest
kiểm tra SHA256 source, các file và đúng phiên bản ORT trước khi chọn tối ưu;
executor còn yêu cầu đúng CPU và ORT build đã qua parity gate.
Đây là kiểm tra nhất quán artifact, không thay thế chữ ký từ nguồn tin cậy.
Sau khi đổi weights hoặc ORT cần build lại. Không dùng graph ALL dành riêng
runtime đã lưu từ benchmark. Python là host chính; không gọi native.exe.

## Xác minh sau tích hợp

Build DLL và bundle thành công. 18 test liên quan đã pass: graph boundaries (3),
runner dynamic (3), routing/integrity/fallback/parity (5), NumPy I/O (7).
Parity route chính với dynamic chính xác từng phần tử FP32 trên 16 row dữ liệu
thực đã dùng ở benchmark trước, gồm có/thiếu SRS; regression còn kiểm tra
Rx/K khác và khôi phục đơn vị vật lý.

Đo ngắn qua runner mới, 3 round, 96 call/mode/config, ORT-only:

| Route | Có SRS p50/p95 (µs) | Thiếu SRS p50/p95 (µs) |
|---|---:|---:|
| Dynamic session.run | 403.75 / 472.23 | 418.50 / 630.55 |
| Luồng chính static + AVX2 + binding | 338.30 / 398.28 | 345.75 / 527.93 |

Median giảm 16,2% / 17,4% trong cùng lượt đo; không cộng phần trăm từ các
benchmark cũ. Báo cáo local: `artifacts/results/student_main_integration.json`.
Mẫu ngắn, dữ liệu đã xem; chưa xác nhận p95 ổn định hoặc full-test mới.
Packing, restore và setup nằm ngoài timer. Hai session có thể cùng tồn tại
sau khi dùng cả route static và dynamic; workspace cache vẫn có giới hạn.
