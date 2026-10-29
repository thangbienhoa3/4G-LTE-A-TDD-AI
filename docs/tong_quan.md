# Tổng quan và cấu trúc project

## Project làm gì?

Trong bộ thu LTE, pilot là tín hiệu đã biết trước. Bộ thu so sánh pilot nhận
được với pilot gốc để ước lượng ảnh hưởng của kênh vô tuyến. Project dùng AI
để suy ra kênh trên cả 14 symbol từ hai vị trí DMRS và thông tin SRS.

Model trả hệ số kênh phức. Bộ tài liệu tập trung vào optional-SRS teacher,
student và runtime CPU; đầu ra cần được bộ thu sử dụng ở bước xử lý tiếp theo.

## Luồng xử lý

```text
Dataset HDF5 và teacher đã bàn giao
  → adapter kiểm tra nguồn, seed và chuẩn bị DMRS/SRS/Doppler
  → distill student bằng PyTorch → đánh giá và xuất ONNX
ONNX Runtime trên CPU
  → chuẩn bị input vật lý → suy luận → hoàn nguyên biên độ kênh
```

Nhãn kênh đúng (`truth`/`target`) chỉ phục vụ huấn luyện và chấm điểm mô phỏng.
Khi suy luận, đầu vào đến từ quan sát bộ thu và metadata hợp lệ.

## Các thư mục

| Vị trí | Trách nhiệm | File nên đọc đầu tiên |
| --- | --- | --- |
| `src/data/` | Đọc HDF5/MAT/PT, kiểm tra shard, tạo manifest, chuẩn bị input optional-SRS | `channel_data.py`, `dataset_manifest.py`, `legacy_history_adapter.py` |
| `src/estimation/` | Hợp đồng feature, mạng, train, fine-tune và đánh giá | `srs_history.py`, `best_optional_srs.py`, `optional_srs_student.py` |
| `src/deployment/` | Đóng gói I/O, chạy ONNX và tạo bundle CPU | `optional_srs_ort.py`, `optional_srs_numpy_io.py`, `prepare_optional_student.py` |
| `src/benchmarks/` | Đo tốc độ, parity và thử tối ưu runtime/native | `benchmark_optional_student_rb_light.py` |
| `configs/` | Hợp đồng optional-SRS | `dmrs_srs_history_v3.json` |
| `notebooks/` | Quy trình thực nghiệm Colab | `best_optional_srs_colab.ipynb`, `optional_srs_student_colab.ipynb` |
| `docs/` | Hướng dẫn, thiết kế và báo cáo | [Mục lục](README.md) |
| `docs/experiments/` | Một phần JSON, log và kết quả trong Git | `best_optional_srs_selection.json` |
| `data/`, `matlab/data/` | Dataset sinh ra hoặc nhận từ bên bàn giao | Không nằm trong Git |
| `artifacts/models/` | Checkpoint `.pt`, model `.onnx`, bundle CPU | Không nằm trong Git |
| `artifacts/results/`, `build/` | Kết quả, graph tối ưu và file đã biên dịch | Không nằm trong Git |
| `artifacts/*.py` | Script phân tích của một số thí nghiệm cũ | Không phải entry point chung |

`requirements-equalizer.txt` là tên dependency cũ. Tên này không có nghĩa Git
hiện có `src/equalizer/`. Các đường dẫn receiver/equalizer trong báo cáo lịch
sử không mô tả cây source hiện tại.

## Model trong phạm vi bàn giao

- Teacher: `artifacts/models/best_optional_srs.pt/.onnx`.
- Student: `artifacts/models/best_optional_student.pt/.onnx`.
- Cả hai dùng DMRS/SRS/Doppler, có mask/noise/power; không có tuổi hay history.

Tên `srs_history.py` và `history_channel_model.py` giữ từ thí nghiệm trước;
đọc [hợp đồng dữ liệu](hop_dong_du_lieu.md) theo API hiện tại.

## Đọc source theo công việc

**Optional-SRS:** `OptionalSrsOrt.workspace()` →
`BoundOptionalSrsWorkspace.infer()` → `OptionalSrsNumpyIO.prepare()/restore()`.
Sau đó đọc `optional_srs_student.py` để hiểu mạng và
`prepare_optional_student.py` nếu cần bundle CPU.

**Train optional-SRS:** `srs_history.py` → `legacy_history_adapter.py` →
`best_optional_srs.py`/`optional_srs_student.py` →
`finetune_best_optional.py`/`distill_optional_srs.py`.

Tiếp theo: [cài đặt](cai_dat.md) và [hợp đồng dữ liệu](hop_dong_du_lieu.md).
