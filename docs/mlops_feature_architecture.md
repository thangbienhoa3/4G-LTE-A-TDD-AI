# Kiến trúc feature và schema cho SISO channel estimator

## Mục tiêu

Pipeline tách bốn trách nhiệm từng nằm chung trong trainer:

1. `channel_contract.py` định nghĩa schema, feature và các hằng số miền LTE.
2. `channel_data.py` thích nghi HDF5, MATLAB và PyTorch về cùng tensor chuẩn.
3. `channel_model.py` áp dụng transform đã version hóa và chạy estimator.
4. `channel_ops.py` dùng chung logic checkpoint, evaluation và benchmark.

Luồng dữ liệu:

```text
HDF5 / MAT / PT
        │
        ▼
SISOChannelDataset ── chọn field theo tên, broadcast metadata
        │
        ▼
FeaturePreprocessor ─ transform được lưu cùng checkpoint
        │
        ▼
SISOChannelEstimator ─ stem + residual blocks + FiLM + head
```

## Thêm field mà không phá model cũ

`X_input` có thể chứa thêm field nếu `feature_names` mô tả đúng thứ tự. Adapter
chỉ lấy những tên có trong `FeatureSpec` của checkpoint. Vì vậy model bảy field
vẫn chạy trên shard tám field và bỏ qua field dư.

Scalar không cần broadcast vào file. Có thể lưu `/metadata/cfo_hz` rồi khai báo:

```json
{
  "name": "cfo_norm",
  "role": "context",
  "source": "metadata",
  "source_name": "cfo_hz",
  "transform": "minmax_normalize",
  "transform_offset": -500.0,
  "transform_scale": 1000.0,
  "required": true
}
```

Adapter broadcast scalar theo frequency/pilot; preprocessor áp dụng đúng transform
ở cả training và inference. Xem cấu hình đầy đủ tại
`configs/feature_spec_with_cfo.example.json`.

Thêm field vào dataset là thay đổi tương thích. Cho model sử dụng field đó vẫn
cần train checkpoint mới vì kích thước `stem` và FiLM thay đổi. Không được nạp
trọng số bảy field vào model tám field bằng cách bỏ qua lỗi shape.

## Quy tắc version

- Additive field: giữ storage schema, model cũ bỏ qua field không biết.
- Đổi đơn vị, ý nghĩa, shape hoặc xóa field: tạo contract/schema mới.
- Checkpoint lưu toàn bộ `feature_spec` và SHA-256 fingerprint.
- Loader báo lỗi khi thiếu field bắt buộc hoặc contract không tương thích.
- Optional field phải có default tường minh.
- MATLAB artifact chứa cùng spec, fingerprint và các index một-based.

## Dataset registry nhẹ

`dataset_manifest.py` thay cho một feature store nặng ở giai đoạn hiện tại. Nó
lưu SHA-256 từng shard, shape, dtype, schema, feature order, split, seed range,
scenario coverage, generator commit nếu shard có ghi lại và revision tạo
manifest. `dataset_id` được suy ra từ nội dung và
semantics của toàn bộ shard:

```powershell
python src/dataset_manifest.py build `
  --files "data/siso_h5/*_part*.h5" `
  --output data/siso_h5/manifest.json
python src/dataset_manifest.py verify data/siso_h5/manifest.json
```

Checkpoint sản xuất nên ghi `dataset_id` của manifest đã review; không dùng
đường dẫn shard làm định danh vì đường dẫn thay đổi mà nội dung có thể giữ nguyên.

## Hard-code hợp lệ và không hợp lệ

Các giá trị `1200`, `14`, vị trí DM-RS, PRB 12 subcarrier và normalization bounds
là hằng số miền của checkpoint hiện tại. Chúng không bị xóa mà được gom tại
`channel_contract.py` và `lte_siso_contract.m`. Các default huấn luyện như crop
300 và overlap 48 cũng được đặt tên. Magic number cục bộ chỉ còn trong test toy,
seed tái lập hoặc scenario stress được tài liệu hóa.

## Comment và docstring

Code tuân theo các nguyên tắc sau:

- Public module, class và function có docstring dạng mệnh lệnh/tóm tắt.
- Multi-line docstring có summary, dòng trống và mô tả contract khi cần.
- Inline comment giải thích **vì sao**, constraint hoặc compatibility decision;
  không lặp lại điều code đã nói rõ.
- Comment là câu hoàn chỉnh và phải được cập nhật cùng code.
- Dùng tên rõ nghĩa và hàm nhỏ trước khi dùng comment để giải thích code rối.
- Validation runtime dùng exception, không dùng `assert`; `assert` dành cho test.

Các quyết định này dựa trên:

- [PEP 8 — Comments và docstrings](https://peps.python.org/pep-0008/#comments)
- [PEP 257 — Docstring conventions](https://peps.python.org/pep-0257/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [Google Documentation Best Practices](https://google.github.io/styleguide/docguide/best_practices.html)
- [Martin Fowler — Code Smell](https://martinfowler.com/bliki/CodeSmell.html)
- [Martin Fowler — Catalog of Refactorings](https://refactoring.com/catalog/)

## Kiểm thử bắt buộc

```powershell
python -m unittest discover -s tests -v
python src/train_siso_channel_estimator.py --smoke-test
python src/evaluate_siso_checkpoint.py `
  --checkpoint artifacts/models/best.pt `
  --test "data/siso_h5/test_part*.h5" --max-samples 2
```

Golden regression của `best.pt` phải giữ nguyên output sau refactor. MATLAB export
cũng phải giữ nguyên weights và reference tensors trước khi schema artifact tăng
từ 1 lên 2.
