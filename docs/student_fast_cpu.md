# Executor AVX2 cho optional-SRS student hiện được giữ

Mốc kết quả 22/10/2026, nhánh lịch sử `codex/student-avx2-max-speed`.
Executor này đã được nối vào `OptionalSrsOrt`. Không train, quantize hoặc
đổi weights/model dynamic gốc trong tối ưu. Các lượt tối ưu tiếp từng được
dừng; tài liệu này ghi cách triển khai đang giữ, không tự khởi động sweep mới.
Người mới xem [cách chạy](huong_dan_chay.md), [luồng CPU](student_fast_cpu.md).

## Cách thực thi

- `StudentExecutor` biểu diễn cả model static B=Rx=1/K=300 bằng một custom
  node; bên trong vẫn có nhiều lớp, không phải một lệnh hoặc convolution.
- Packing gộp slice/mask/concat/broadcast Doppler; ORT Log/ReduceMean giữ
  hành vi số học gốc.
- Projection FiLM bốn input dùng AVX2/FMA có thứ tự rõ ràng để khớp native
  Gemm đã xác minh; transpose weights một lần khi khởi tạo. Residual/FiLM
  nhân/cộng riêng, không fast-math hoặc tự gộp FMA.
- Bốn depthwise Conv1D/ReLU dùng AVX2 theo tần số, dilation 1/2/4/8,
  padding/biên/phần dư xử lý tường minh.
- Stem/expand/project/head pointwise dùng native ORT Conv/FusedConv qua API
  gọi op. Constant được kiểm tra/copy một lần; scratch riêng mỗi call.
- Head gộp nội suy baseline/transpose/add và ghi thẳng layout output public.
- NumPy prepare/restore, đơn vị vật lý, binding, LRU, output dùng chung buffer
  và runner riêng mỗi worker giữ nguyên.

## Kết quả đo lịch sử

FP32 CPU một thread, tắt spinning; bảy vòng xoay thứ tự, 16 row thật đã xem
mỗi chế độ ×8 call/row/vòng =896 mẫu/config/chế độ. Ba warmup/row, nghỉ
0,15 s sau config. Chỉ tính ORT binding, không prepare/restore/copy/setup/profile.
Trong bảng With/No SRS là có/thiếu SRS, đơn vị µs:

| Chế độ | Static+residual fusion cũ p50/p95 µs | Executor p50/p95 µs | Mức giảm p50 | Số vòng thắng median |
|---|---:|---:|---:|---:|
| with_srs | 346.80/413.35 | 190.70/301.55 | 45.01% | 7/7 |
| no_srs | 346.15/440.85 | 190.80/261.60 | 44.88% | 7/7 |

Chưa đạt mục tiêu 150 µs. Số đo warm ngắn, không bảo đảm throughput dài hạn,
nhiệt độ hoặc tail latency ổn định.

Screen host qua workspace thực, ba vòng ×16 row/chế độ ×4 call/row, tách
khỏi phép xác nhận trên:

| Chế độ | entry.run chính p50 µs | prepare+run+restore chính p50 µs | C++ chỉ ORT p50 µs |
|---|---:|---:|---:|
| with_srs | 202.25 | 475.50 | 186.70 |
| no_srs | 197.35 | 457.25 | 185.60 |

C++ dùng cùng runtime/model/DLL và output khớp chính xác. Process khác và
chỉ 48 mẫu/chế độ nên chênh nhỏ chưa cô lập overhead Python. Python vẫn là
host chính. Chú ý chênh giữa ORT-only và cả prepare+run+restore.

## Độ đúng và phạm vi

1.200 row test 25 RB mỗi chế độ khớp chính xác output chuẩn hóa và vật lý
với dynamic gốc, tổng 2.400 so sánh. NMSE mỗi row không đổi, gồm nhóm SNR<0
và Doppler>=200 Hz. Điều này giữ accuracy và giới hạn của student, không
khắc phục điểm yếu student so teacher ở nhóm khó.

Parity khi build: 64 case quan sát vật lý tổng hợp. Báo cáo cũ ghi 25 test
liên quan pass về topology/constants/contract, mask, scratch đồng thời,
dilation/biên vector, routing/hash/CPU fallback. Git hiện không có `tests/`
Python để chạy lại suite này. Không có xác nhận train suite mới/BLER/OTA/
accuracy đa băng chỉ từ tối ưu.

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


## Các hướng không được chọn

Project+FiLM fusion, pointwise viết tay, full custom convolution, Gemm trực
tiếp, Conv2D/NCHWc, hai/ba thread chưa thắng executor ở cả hai chế độ.
Conv2D còn drift khoảng 6,6e-7, trượt tiêu chí exact. Switch thử nghiệm vẫn
để tái lập; deployment build executor đã chọn với native pointwise Conv.

## Tái lập và chứng cứ

```powershell
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast.py --rows 8 --rounds 3 --repeats 3 --report-name screen.json
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast.py --rows 16 --rounds 7 --repeats 8 --only executor --report-name confirmation.json
.venv/Scripts/python.exe src/benchmarks/verify_student_fast.py
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast_hosts.py
```

Các lệnh cần dataset/binary cũ ngoài Git; xem source để đặt đúng path.
Bộ unittest lịch sử cần nhận lại `tests/` trước khi chạy, không coi zero-test
là pass. Timing raw/median/hash/parity/host tại
`artifacts/results/student_fast/{screen,confirmation,full_parity,hosts}.json`.
Host comparison dùng `native.exe` do `build_student_fusion_native.cmd` build.
