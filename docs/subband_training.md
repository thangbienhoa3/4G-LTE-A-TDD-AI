# Training CE full band ở 5/10 MHz

`matlab/generate_siso_channel_data.m` mặc định sinh waveform LTE native 5 và
10 MHz, tương ứng 25/50 PRB, 300/600 subcarrier. Không lấy crop từ waveform
20 MHz. Mỗi shard chứa một băng thông; Python đọc `X_input [N,7,K,2]` và
`Y_target [N,2,K,14]`. Vẫn đọc được shard 20 MHz/schema v2 cũ.

## Sinh dữ liệu

Chạy từ thư mục gốc project trong MATLAB:

```matlab
addpath('matlab');
generate_siso_channel_data('data/siso_multiband', ...
    BandwidthMHz=[5 10], SamplesPerSeed=10, ...
    MaxShardMiB=128, BatchSize=64, NumWorkers=4);
```

Mỗi băng thông có 7.000 train, 1.500 validation và 1.500 test: tổng 20.000 mẫu.
Tensor trước nén khoảng 1,51 GB (1,41 GiB), chưa tính metadata/HDF5 overhead.
Gzip level 5 giữ nguyên; dung lượng thực tế phụ thuộc dữ liệu.

| Băng thông | K | Tensor/mẫu | Mẫu tối đa/shard mặc định | Số shard train/val/test |
|---|---:|---:|---:|---:|
| 5 MHz | 300 | 50.400 byte | 2.659 | 3 / 1 / 1 |
| 10 MHz | 600 | 100.800 byte | 1.330 | 6 / 2 / 2 |

`SamplesPerFile` là giới hạn số mẫu bổ sung; số mẫu thực tế còn bị chặn bởi
`MaxShardMiB`. 128 MiB là ngân sách tensor và metadata ước lượng **trước nén**,
không phải cam kết kích thước file trên đĩa hoặc tổng RAM của MATLAB.
Buffer X/Y của mỗi shard dưới 128 MiB; worker, waveform và nén dùng RAM bổ sung.
Giảm `MaxShardMiB` hoặc `NumWorkers` nếu máy ít RAM. `BatchSize` điều khiển
HDF5 chunk/write/read-back; không phải số mẫu của cả shard.

Tên file: `train_bw05_part0001.h5`, `train_bw10_part0001.h5`, tương tự val/test.
Metadata lưu bandwidth, PRB, K, UE/SRS config và seed offset. SRS BWConfig=2
ở 5 MHz (24 PRB sounding), BWConfig=0 ở 10 MHz (48 PRB sounding).

Seed namespace cố định theo băng thông, độc lập với thứ tự `BandwidthMHz`:
5 MHz dùng offset 0, 10 MHz 1000, 20 MHz 2000, cộng thêm `SeedOffset` của người
dùng. Mỗi namespace tách train 1–700, val 701–850, test 851–1000.
Không tái dùng các seed test này cho training/tuning của run khác.

Có thể chọn `BandwidthMHz=5`, `BandwidthMHz=10` hoặc `[5 10 20]`.
Generator kiểm tra physics ở từng băng thông và từ chối ghi đè shard/partial.
Nên dùng thư mục mới, riêng với dữ liệu cũ.

## Kiểm tra và train

```powershell
python src/data/sanity_check_siso_h5.py data/siso_multiband
python src/data/dataset_manifest.py build --files "data/siso_multiband/*_part*.h5" --output data/siso_multiband/manifest.json
python src/estimation/train_siso_channel_estimator.py --train "data/siso_multiband/train*_part*.h5" --val "data/siso_multiband/val*_part*.h5" --dataset-manifest data/siso_multiband/manifest.json --chunk-size 0 --chunk-overlap 0 --batch-size 16 --output-dir artifacts/checkpoints/siso_fullband
```

Cả CE trainer và student distillation mặc định `--chunk-size 0 --chunk-overlap 0`:
train và validation gọi model một lần trên toàn băng thông native của mẫu.
Batch chỉ chứa cùng K; không padding, không crop, không bỏ batch cuối. Mọi mẫu
được dùng đúng một lần/epoch. Shuffle theo HDF5 block giảm giải nén lặp lại.
Nếu có GPU, thêm `--device cuda --amp`; tăng batch-size sau khi kiểm tra VRAM.

Checkpoint lưu chunk_size=0 để inference hiểu là full native band. Các
checkpoint cũ vẫn giữ window/overlap đã lưu. Không resume run crop 300/48
với chế độ mới; train vào output directory mới. Nên retrain teacher full band
trước khi distill student. Nếu dùng teacher cũ, output teacher theo window
trong checkpoint; student vẫn được train full band.

```powershell
python src/estimation/train_siso_student_distill.py --teacher artifacts/checkpoints/siso_fullband/best.pt --train "data/siso_multiband/train*_part*.h5" --val "data/siso_multiband/val*_part*.h5" --dataset-manifest data/siso_multiband/manifest.json --batch-size 16 --output-dir artifacts/checkpoints/student_fullband
python src/estimation/evaluate_siso_checkpoint.py --checkpoint artifacts/checkpoints/student_fullband/best.pt --test "data/siso_multiband/test*_part*.h5"
```

Crop thủ công vẫn có thể dùng cho thí nghiệm lịch sử trên một băng thông,
ví dụ `--chunk-size 300 --chunk-overlap 48` với shard 20 MHz. Với tập mixed
bandwidth, dùng chế độ full band. Benchmark/export ONNX hiểu checkpoint mới;
native MATLAB weight export lưu K cụ thể của shard parity được chọn.

Phạm vi vẫn là SISO, normal CP, full allocation và pilot-only waveform;
thay đổi này không bổ sung partial PRB, payload hay impairment RF.
