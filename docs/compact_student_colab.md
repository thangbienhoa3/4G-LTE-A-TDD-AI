# Student SISO 16x3 với knowledge distillation

## Kiến trúc được triển khai

`src/estimation/compact_channel_model.py` giữ các ý tưởng chính của model gốc: feature
contract nằm trong model, baseline nội suy tuyến tính từ hai pilot, residual
depthwise/pointwise, FiLM theo metadata và head gập hai pilot thành channel.
Các thay đổi mặc định là:

- 16 hidden channels và 3 residual blocks;
- `BatchNorm2d` với running statistics thay cho `GroupNorm`;
- `ReLU` thay cho `SiLU`;
- một `Linear` FiLM sinh toàn bộ `gamma/beta` cho ba block, thay vì ba GEMM;
- BatchNorm có thể được fold vào depthwise convolution sau khi train.

CLI cho phép A/B bằng `--normalization batch|channel|group|none` và
`--activation relu|hardswish|silu`. `batch + relu` là cấu hình nên thử trước.

Loss trên từng sample là:

```text
L = (1 - w) * NMSE(student, ground_truth)
  + w       * NMSE(student, teacher_output)
```

Mặc định `w=0.3`. Teacher chạy ở `eval()` và không lưu gradient. Checkpoint lưu
SHA-256 của teacher, nên resume sẽ từ chối nếu vô tình đổi teacher.

## Chạy trên Google Colab

Trong Colab, chọn **Runtime > Change runtime type > T4 GPU**. Mount Drive:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Đặt project ở `/content/4G-LTE-A-AI` (clone hoặc upload code vào đó), sau đó:

```python
%cd /content/4G-LTE-A-AI
!pip install -q numpy h5py
```

Ví dụ dưới đây giả sử dataset đã được copy vào local runtime để HDF5 đọc nhanh,
còn teacher và output nằm trên Drive để không mất khi runtime bị reset:

```python
TEACHER = "/content/drive/MyDrive/4G-LTE-A-AI/checkpoints/siso_fullband/best.pt"
OUTPUT = "/content/drive/MyDrive/4G-LTE-A-AI/checkpoints/student_16x3_bn_relu"
DATA = "/content/siso_multiband"
```

Nếu dữ liệu đang ở Drive, copy một lần vào local runtime:

```python
!mkdir -p /content/siso_multiband
!cp /content/drive/MyDrive/4G-LTE-A-AI/data/siso_multiband/*.h5 /content/siso_multiband/
```

Kiểm tra dữ liệu rồi train:

```python
!python src/data/sanity_check_siso_multiband.py {DATA}
!python src/estimation/train_siso_student_distill.py \
  --teacher {TEACHER} \
  --train "{DATA}/train*_part*.h5" \
  --val "{DATA}/val*_part*.h5" \
  --output-dir {OUTPUT} \
  --channels 16 \
  --blocks 3 \
  --normalization batch \
  --activation relu \
  --distill-weight 0.3 \
  --chunk-size 0 \
  --chunk-overlap 0 \
  --batch-size 16 \
  --shuffle-mode chunk \
  --workers 2 \
  --log-every 10 \
  --validate-every 2 \
  --validation-window-batch-size 1 \
  --epochs 50 \
  --patience 10 \
  --device cuda \
  --amp \
  --benchmark
```

Nếu GPU báo hết VRAM, giảm `--batch-size` từ 16 xuống 8 hoặc 4. Giữ
`--chunk-size 0 --chunk-overlap 0` để train/validation toàn band.
`--validation-window-batch-size` không tăng bộ nhớ ở chế độ full band.

`shuffle-mode=chunk` vẫn dùng mỗi sample đúng một lần trong một epoch.
Mẫu được gom theo băng thông: batch 5 MHz có K=300, batch 10 MHz có K=600.
Model nhận toàn bộ band, không crop hoặc padding. Mặc định chunk-size/overlap
đều bằng 0; xem `docs/subband_training.md` để sinh dữ liệu native và cấu hình shard.

Trainer chỉ tái dùng `best_nmse` của teacher nếu danh sách validation shards
khớp run teacher. Nếu khác, tự tính teacher validation một lần rồi cache.
`--recompute-teacher-val` buộc tính lại mốc teacher. Teacher cũ vẫn được suy
luận theo window của checkpoint; nên train teacher full band trước.

Resume sau khi Colab ngắt phiên:

```python
!python src/estimation/train_siso_student_distill.py \
  --teacher {TEACHER} \
  --train "{DATA}/train*_part*.h5" \
  --val "{DATA}/val*_part*.h5" \
  --output-dir {OUTPUT} \
  --resume "{OUTPUT}/latest.pt" \
  --channels 16 --blocks 3 \
  --normalization batch --activation relu \
  --distill-weight 0.3 \
  --chunk-size 0 --chunk-overlap 0 \
  --batch-size 16 --shuffle-mode chunk --workers 2 \
  --log-every 10 --validate-every 2 \
  --validation-window-batch-size 1 \
  --epochs 50 --patience 10 \
  --device cuda --amp
```

Mọi tham số kiến trúc, loss, full-band/window và đúng file teacher phải giống run cũ khi
resume. `epochs` là tổng số epoch mong muốn, không phải số epoch chạy thêm.
`patience` được tính theo số lần validation, không phải số epoch, khi
`validate-every` lớn hơn 1.

## Đánh giá và tiêu chí 0,1 dB

Mỗi epoch ghi `student_teacher_gap_db` vào `metrics.jsonl`:

```text
student_teacher_gap_db = student_val_nmse_db - teacher_val_nmse_db
```

Giữ candidate khi gap không lớn hơn `0.1`. Sau đó phải xác nhận trên test split
độc lập bằng cùng script đánh giá:

```python
!python src/estimation/evaluate_siso_checkpoint.py \
  --checkpoint {TEACHER} \
  --test "{DATA}/test*_part*.h5" \
  --batch-size 16 --device cuda --amp \
  --output /content/teacher_test.json

!python src/estimation/evaluate_siso_checkpoint.py \
  --checkpoint "{OUTPUT}/best.pt" \
  --test "{DATA}/test*_part*.h5" \
  --batch-size 16 --device cuda --amp \
  --output /content/student_16x3_test.json
```

Lấy `student.model_nmse_db - teacher.model_nmse_db`. Giá trị dương là student
tệ hơn. Không chọn model chỉ dựa trên validation gap.

## Các ablation tiếp theo

Giữ mọi cờ khác như nhau và đổi từng yếu tố, dùng output directory khác:

```text
--normalization channel --activation relu
--normalization none    --activation relu
--normalization batch   --activation hardswish
--normalization batch   --activation silu
```

Nếu `16x3` đạt ngưỡng 0,1 dB, bước tiếp theo là thử `16x2`. Nếu không đạt, thử
`24x3` trước khi tăng độ sâu. So sánh cả NMSE, số parameter và batch-1 latency;
không suy ra latency chỉ từ FLOP.

## Fold BatchNorm khi inference

Sau khi load checkpoint bằng `build_model_from_checkpoint`, có thể tạo một copy
đã fold BatchNorm. Output được giữ tương đương ở chế độ eval:

```python
import torch
from estimation.channel_ops import build_model_from_checkpoint

checkpoint = torch.load("student_16x3/best.pt", map_location="cpu", weights_only=True)
model, feature_spec = build_model_from_checkpoint(checkpoint)
model.eval()
model = model.fused_for_inference()
```

Checkpoint training vẫn lưu model chưa fuse để resume được. MATLAB exporter cũ
giả định state-dict của model 32x4 nên chưa hỗ trợ trực tiếp compact checkpoint;
evaluator PyTorch dùng chung đã hỗ trợ cả hai biến thể.

