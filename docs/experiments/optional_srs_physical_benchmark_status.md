# Optional-SRS physical benchmark: trạng thái 01/11/2026

## Cách chạy

Từ gốc repository:

```powershell
$env:PYTHONPATH = 'src'
& .venv/Scripts/python.exe src/benchmarks/benchmark_optional_srs_physical.py --data matlab/data/lte_benchmark --output artifacts/results/optional_srs_lte_smoke4_20261101 --rows 4 --rounds 2 --warmup 1
& .venv/Scripts/python.exe src/benchmarks/benchmark_optional_srs_physical.py --data matlab/data/lte_benchmark --output artifacts/results/optional_srs_lte_full_20261101 --rounds 5 --warmup 3 --timing-rows-per-scenario 16
```

Mỗi output phải là thư mục chưa tồn tại. `--rows` chỉ dành cho smoke test. CLI xuất
`samples.csv` (NMSE từng mẫu), `accuracy.csv` (các điểm SNR và số mẫu),
`report.json` (hash, route, môi trường, thời gian thô và percentile), README,
cùng biểu đồ PNG/SVG cho từng scenario, chế độ SRS và K.

## Hợp đồng và phép đo

CLI chỉ nhận shard `test_*.h5` pilot-only schema v2 thuộc manifest LTE đã hoàn
tất. Guard `data.lte_benchmark.inspect_benchmark` kiểm generator, feature
order, split, cấu hình UE/SRS, scaling, metadata và noise/SNR; CLI kiểm thêm
inventory của manifest, scenario và nội suy comb trên từng block trước khi dùng.
Target và LS pilot được hoàn về đơn vị kênh vật lý bằng RMS lưu trong
metadata; SRS chỉ lấy các RE comb đo thực. Thiếu SRS dùng mask và tín hiệu SRS
bằng 0. Noise và Doppler là metadata oracle của mô phỏng.

LS trên toàn grid dùng nội suy tuyến tính theo thời gian giữa DMRS symbol 3/10
(zero based), giữ giá trị biên ngoài hai symbol. Mỗi NMSE lấy tổng trên Rx, K và
14 symbol của **một mẫu**, từ chối target năng lượng bằng 0. Tại mỗi SNR,
trung bình các tỷ số tuyến tính rồi lấy `10 log10`. Scenario, chế độ SRS và K
được tách riêng. Chỉ ghi nhãn executor khi workspace dùng static session đúng
route `static_avx2_executor_bound`. Dữ liệu LTE hiện có K=1200 nên route là
`dynamic_bound`; không crop xuống K=300.

Thời gian bắt đầu ở các mảng vật lý contiguous đã có trong Python, gồm prepare,
ORT và restore về complex64 vật lý. `total_us` đo trực tiếp quanh cả ba bước.
Đọc HDF5, chuyển MATLAB/Python, tạo LS receiver, khởi tạo session và warm-up
không nằm trong phép đo. Một thread ORT, tắt spinning; cùng row cho các cấu
hình hợp lệ, warm-up từng row và xoay thứ tự cấu hình theo round. Mặc định đo
16 row đầu mỗi scenario, năm round mỗi row; toàn bộ row vẫn được chấm NMSE.
Output buffer tái dùng.

## Kết quả kiểm tra hiện tại

Người dùng đã chọn `matlab/data/lte_benchmark` hiện có (dấu gạch dưới). Manifest
khai báo 15 scenario, 54.000 mẫu pilot-only, K=1200. CLI đã kiểm tra 120 shard,
chấm toàn bộ 54.000 mẫu cho mỗi chế độ SRS và xuất 3.240 điểm accuracy: mỗi
scenario có 36 điểm SNR, mỗi điểm 100 mẫu, cho ba phương pháp và hai chế độ.
Có 60 đồ thị PNG và 60 SVG tại `artifacts/results/optional_srs_lte_full_20261101`.
Smoke 4 mẫu riêng tại `artifacts/results/optional_srs_lte_smoke4_20261101`.

Trung bình cân bằng trên 54.000 mẫu mỗi chế độ, dB của trung bình NMSE tuyến
tính từng mẫu (không lấy trung bình dB):

| Chế độ | LS | Teacher ONNX | Student ONNX |
| --- | ---: | ---: | ---: |
| Có SRS | −3,3253 dB | −16,8560 dB | −17,0824 dB |
| Không SRS | −3,3253 dB | −16,5404 dB | −16,6831 dB |

Latency tổng p50/p95 gộp 1.200 phép đo mỗi cấu hình/chế độ (16 row × 15
scenario × 5 round), đầu vào K=1200, µs:

| Chế độ | Teacher ONNX | Student ONNX |
| --- | ---: | ---: |
| Có SRS | 3.753,85 / 5.893,17 | 1.535,35 / 2.409,41 |
| Không SRS | 3.757,85 / 5.880,83 | 1.533,00 / 2.415,56 |

Các con số trên gộp những scenario đã tách trong CSV/đồ thị; dùng số theo
scenario khi phân tích profile hoặc Doppler. Latency đo 16 row đầu mỗi scenario,
không phải toàn bộ 54.000 row; raw time và thống kê riêng từng scenario nằm
trong `report.json`. Đây là benchmark Python CPU với input vật lý đã có trong
bộ nhớ, không phải thời gian cả receiver hay MATLAB.

Artifact tại máy này:

| Artifact | SHA-256 |
| --- | --- |
| `artifacts/models/best_optional_srs.onnx` | `7ea36448e173c0971ae2c9efe69ee46fa6789fcfc0ef566367b9106c100d0a20` |
| `artifacts/models/best_optional_student.onnx` | `7c3ff6b3869dd73babf34662515b82b76fc0b8ca4e5eb718463885585699c264` |
| `artifacts/models/student_cpu/manifest.json` | `73e497785445a87f7133484a2e40cb691beb461d8acbc6a6e67968dc5bc939d5` |
| `artifacts/models/student_cpu/fast.onnx` | `a9e3e6f3f1c87d0258ee4fe5ade8183337e37b9ff735948c15c3d3ec547b3de9` |
| `artifacts/models/student_cpu/fast.dll` | `6b2604521db3cdd20c3bd338b1cefc891108a16a35cda82708ea866989d92024` |

Trên máy này, kiểm tra inference độc lập với input tổng hợp xác nhận teacher và
student dynamic trả complex64 `[1,1,300,14]` hữu hạn; bundle qua
`OptionalSrsOrt` vào `static_avx2_executor_bound`. Đây là kiểm tra route và
smoke inference, không phải benchmark hoặc chứng cứ parity trên dữ liệu yêu cầu.
Hai input tổng hợp cùng shape K=300, có/không SRS, cho output vật lý student
dynamic và executor khớp chính xác (`max_abs_drift = 0` trong lần kiểm tra này).
Bundle manifest ràng buộc student SHA, shape `[1,1,300]`, ONNX Runtime 1.30.0,
hash fast graph/DLL, CPU và hash build ORT; runner đã chấp nhận các điều kiện
này tại lúc tạo workspace K=300. Shape khác phải kiểm route workspace riêng.

Đã chạy `py_compile`, CLI `--help` và 6 unit tests thành công. Smoke 4 mẫu
đã tạo 18 điểm accuracy và bốn nhóm latency (hai mode SRS × hai model ONNX).
Full run hoàn tất với 108.000 row trong `samples.csv` (54.000 × hai mode),
3.240 điểm trong `accuracy.csv`, 60 nhóm latency và số đo thô trong
`report.json`. Đồ thị full cho EPA/5 Hz đã được mở và kiểm tra trực quan.

## Dữ liệu cần bổ sung

Để có cột executor trong benchmark thời gian, cần một nguồn test được kiểm toán
có allocation vật lý B=Rx=1, K=300, cùng hợp đồng optional-SRS. Nguồn LTE
pilot-only hiện có chỉ K=1200; không biến đổi allocation để tạo kết quả K=300.
