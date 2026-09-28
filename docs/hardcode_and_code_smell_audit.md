# Hard-code và code-smell audit

## Phạm vi

Đã rà soát toàn bộ `src/*.py`, các entry point MATLAB, trainer, evaluator,
exporter, dataset checker và hai notebook source đã được chuyển vào thư mục
`notebooks/`. Hard-code được phân loại theo semantics thay vì xóa cơ học mọi số.

## Các smell đã xử lý

| Smell | Trước refactor | Cách xử lý |
|---|---|---|
| God module | Trainer SISO chứa schema, I/O, transform, model, evaluation và checkpoint | Tách thành `channel_contract`, `channel_data`, `channel_model`, `channel_ops` |
| Positional feature coupling | Bảy channel và slice `4:` bị khóa cứng | `FeatureSpec`, chọn field theo tên và index được derive |
| Training-serving skew | Transform legacy nằm trong nhánh `forward`, semantics không serialize đầy đủ | `FeaturePreprocessor` composition và fingerprint trong checkpoint |
| Schema inferred by extension | `.h5` mặc định v2, `.mat/.pt` mặc định legacy | HDF5 v2 đọc attributes; legacy đi qua adapter tường minh |
| Invalid compatibility check | Evaluator so contract checkpoint với chính checkpoint | Dataset được mở bằng spec checkpoint và từ chối mismatch |
| Duplicated constants | `1200`, `14`, pilots, bounds lặp ở nhiều Python/MATLAB file | `channel_contract.py` và `lte_siso_contract.m` |
| Repeated residual blocks | Neural receiver khai báo và gọi bốn block thủ công | Tạo block theo vòng lặp, giữ tên state-dict cũ |
| Private-member access | Trainer gọi `model._neural_receiver` | Public read-only property `neural_receiver` |
| Non-atomic persistence | Neural receiver ghi trực tiếp checkpoint/weights | Ghi `.tmp` rồi replace |
| Production assertions | Python data checker dùng `assert` cho dữ liệu ngoài | Exception tường minh; `assert` chỉ còn trong smoke test |
| Missing lineage | Checkpoint chỉ lưu path shard | Manifest SHA-256, `dataset_id`, coverage và Git revision |
| Duplicated export forward pass | Exporter viết lại stem/block/FiLM/head | `forward_with_intermediates()` dùng đúng model implementation |

## Hằng số còn lại có chủ đích

- `1200` subcarrier, `14` symbol, pilot `[3,10]` và PRB width `12` mô tả contract
  của checkpoint LTE 20 MHz hiện tại. Chúng được khai báo một lần ở mỗi runtime.
- Crop `300`, overlap `48`, width `32` và bốn residual block là default có tên,
  có thể override bằng CLI và được lưu trong checkpoint.
- Seed trong smoke test và simulation là input tái lập, không phải cấu hình ẩn.
- Các ma trận SNR/Doppler trong `run_best_pt_3gpp_test_suite.m` là test plan đã
  tài liệu hóa, không được thay bằng global model constant.
- `normalize_siso_model.m` giữ literal của schema 1 chỉ trong compatibility
  adapter. Schema 2 trở đi đọc kích thước và indices từ artifact.
- LTE simulator online vẫn cố định 1200-by-14 theo giới hạn mô hình hiện tại và
  fail rõ ràng nếu artifact khai báo grid khác.

## Quy tắc cho thay đổi tiếp theo

1. Hằng số ảnh hưởng tensor contract phải vào contract module, không đặt trong
   loader/model/evaluator.
2. Field mới phải có tên, role, source, transform, bounds và required/default.
3. Không bắt lỗi shape khi load weights rồi bỏ qua; train checkpoint mới.
4. Comment giải thích constraint, nguyên nhân hoặc compatibility decision.
5. Behavior được nêu trong docstring phải có unit, smoke hoặc parity test.
