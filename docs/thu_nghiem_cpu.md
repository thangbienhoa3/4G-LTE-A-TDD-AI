# Đo đạc phương án tối ưu CPU mới nhất

Mốc kết quả 22/10/2026: executor AVX2 `StudentExecutor` cho optional-SRS
student, route `static_avx2_executor_bound`, B=Rx=1/K=300 (25 RB).
Tài liệu chỉ giữ đo đạc của phương án hiện được chọn; baseline trong bảng
được đo cùng lượt để đối chiếu. Cách triển khai và build ở
[executor và runtime CPU](student_fast_cpu.md).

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

## Tái lập và nguồn số đo

Chạy từ gốc repository sau khi chuẩn bị dataset, model và DLL theo
[hướng dẫn executor](student_fast_cpu.md#build-và-phân-phối):

```powershell
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast.py --rows 16 --rounds 7 --repeats 8 --only executor --report-name confirmation.json
.venv/Scripts/python.exe src/benchmarks/verify_student_fast.py
.venv/Scripts/python.exe src/benchmarks/benchmark_student_fast_hosts.py
```

Các lệnh cần dataset/binary cũ ngoài Git; xem source để đặt đúng path.
So sánh host cần `native.exe` được build bởi
`src/benchmarks/build_student_fusion_native.cmd`.

Báo cáo gốc trong `artifacts/results/student_fast/`:

- `confirmation.json`: timing raw, p50/p95, median từng vòng, hash và cấu hình.
- `full_parity.json`: đối chiếu output và NMSE trên 1.200 row mỗi chế độ.
- `hosts.json`: timing qua workspace Python và host C++, cùng kiểm tra parity.

Đây là số đo đã ghi nhận, không phải kết quả chạy lại khi biên tập tài liệu.
Các lượt đo có biên timing khác nhau; không cộng tỷ lệ cải thiện giữa các lượt.
