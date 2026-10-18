# Fine-tune PUSCH payload và metadata sai trên Colab

Notebook: `notebooks/pusch_payload_finetune_colab.ipynb`.
Tạo lại bundle từ source hiện tại và checkpoint trước khi upload:

```powershell
Compress-Archive -Path src,configs,docs,notebooks,artifacts/models -DestinationPath artifacts/pusch_payload_colab_bundle.zip -Force
```

Dữ liệu đầy đủ được upload riêng theo hướng dẫn dưới đây.
Một script chung: `src/estimation/finetune_pusch.py` với ba lệnh `train`, `evaluate`, `export`.
Không thay kiến trúc, không ghi đè checkpoint gốc. Không cần build C++.
Mô tả từng lớp, tensor, FiLM và loss: [Kiến trúc fine-tune PUSCH](pusch_finetune_architecture.md).

## Dữ liệu thật trong mô phỏng

Sinh dữ liệu trên máy có **MATLAB + LTE Toolbox**, rồi đưa HDF5 lên Drive.
Colab chỉ cần Python/PyTorch, không cần MATLAB. Payload là bit ngẫu nhiên được
mã hóa UL-SCH, điều chế QPSK và truyền qua kênh, không phải dữ liệu đo ngoài thực địa.

```matlab
addpath('matlab');
% 48.000 mẫu: train 33.600, val 7.200, test 7.200.
generate_siso_channel_data('data/pusch_payload_full', ...
    PuschPayload=true, AllocationRB=[6 15 25 50 75 100], ...
    SamplesPerSeed=8, SeedOffset=20000, LowSNRFraction=0.7, ...
    MaxShardMiB=128, UseParallel=true);
```

Cell 100 RB/20 MHz, cấp phát liên tục ở giữa cell; TDD cấu hình 0, normal CP,
I_TBS=6, RV=0. SRS ở subframe 2, PUSCH ở subframe 3 tiếp theo, tuổi SRS 1 ms.
EPA/EVA/ETU và Doppler 0/5/30/70/100/300 Hz. 70% mẫu lấy SNR đều trong 0–10 dB,
30% giữ lịch phủ -5…30 dB; do đó tỷ lệ tổng trong 0–10 dB kỳ vọng khoảng 79%.
Kênh không đổi profile/Doppler bên trong một trajectory; các trajectory khác nhau
có thống kê khác nhau. Không mô phỏng bước nhảy Doppler vật lý trong cùng trajectory.

DM-RS và SRS đều có AWGN. Truth lấy từ `lteULPerfectChannelEstimate`, dùng chung
time/phase reference với waveform. Chỉ RMS của LS được dùng chuẩn hóa, không dùng
truth để chuẩn hóa. HDF5 vẫn lưu metadata vật lý đúng.

Tách seed theo trajectory và theo RB; các mẫu từ cùng seed không đi qua hai split.
Generator lưu hash mã nguồn và thông số trong HDF5. Script fine-tune lưu hash dữ
liệu, hash checkpoint khởi tạo/teacher và danh sách seed của train/val.

```bash
python src/data/sanity_check_siso_h5.py data/pusch_payload_full
```

### Tiếp tục khi sinh dữ liệu bị ngắt

Chạy lại cấu hình cũ với `Resume=true`. Chỉ chạy sau khi generator trước đã
dừng; không chạy hai generator trên cùng thư mục.

```matlab
generate_siso_channel_data('data/pusch_payload_full', ...
    PuschPayload=true, AllocationRB=[6 15 25 50 75 100], ...
    SamplesPerSeed=8, SeedOffset=20000, LowSNRFraction=0.7, ...
    MaxShardMiB=128, UseParallel=true, NumWorkers=4, ...
    AllowSerialFallback=false, Resume=true);
```

Generator kiểm tra toàn bộ shard hoàn chỉnh ở bước đầu: cờ `complete`, shape,
cấu hình vật lý, seed/danh sách mẫu, metadata, chuẩn hóa và tính hữu hạn của
tensors. File hợp lệ được giữ nguyên và bỏ qua. Nếu không khớp hoặc bị hỏng,
lệnh báo lỗi và giữ file, không xóa `.partial` nào ở bước này. Sau khi kiểm tra
thành công, các `.partial` thuộc shard đang yêu cầu được xóa và sinh lại.
Không khôi phục từng mẫu còn nằm trong RAM. Shard đã hoàn thành không bị tính lại.

Giữ nguyên SamplesPerSeed, SeedOffset, LowSNRFraction và cách chia shard
(`SamplesPerFile`, `MaxShardMiB`). Có thể đổi số worker hoặc BatchSize.
Phiên bản trước khi có resume đang chạy trong phiên làm việc này được nhận diện
bằng hash mã nguồn chính xác; phiên bản mới lưu thêm hash các hàm vật lý để
thay đổi logging/resume không làm mất khả năng tiếp tục. Phiên bản nguồn cũ
không được nhận diện sẽ bị từ chối, tránh trộn dữ liệu khác thuật toán.

Kiểm tra regression trong MATLAB:

```matlab
addpath('tests');
test_generator_resume;
```

Test sinh dữ liệu nhỏ trong thư mục riêng và xác minh bỏ qua không đổi bytes,
sinh lại có X/Y giống hệt, từ chối sai seed/file incomplete/NaN và giữ file khi
kiểm tra thất bại. Với `Resume=false` mặc định, đầu ra đã tồn tại vẫn báo lỗi.

## Chạy Colab

1. Upload ZIP bundle vào `MyDrive/PUSCH/pusch_payload_colab_bundle.zip`.
2. Upload notebook vào Colab và chọn runtime GPU.
3. Chạy từ đầu với dataset đầy đủ.
4. Để huấn luyện thật, upload thư mục HDF5 lớn vào
   `MyDrive/PUSCH/data/pusch_payload_full` và chỉnh số epoch.
   Notebook copy dữ liệu vào ổ local Colab để tránh đọc từng batch qua Drive.
5. Kết quả được sao lưu vào một thư mục run riêng trên Drive sau mỗi bước train.
   `latest.pt` chỉ lưu weights; script này không hỗ trợ tiếp tục optimizer giữa
   hai phiên Colab. Có thể fine-tune lại từ checkpoint đó với LR/optimizer mới.

### Thư mục làm việc `/content/pusch_project`

Notebook tự giải nén bundle vào `/content/pusch_project` và chuyển thư mục làm
việc vào đó. Các đường dẫn `src/...`, `configs/...`, `artifacts/...` trong các
cell đều tính từ thư mục này. Không chạy các lệnh đó từ `/content` hoặc từ Drive.

Nếu cần chuẩn bị thủ công, chạy cell sau sau khi mở Colab:

```python
from google.colab import drive
from pathlib import Path
import zipfile
import os

drive.mount('/content/drive')
PROJECT = Path('/content/pusch_project')
BUNDLE = Path('/content/drive/MyDrive/PUSCH/pusch_payload_colab_bundle.zip')
with zipfile.ZipFile(BUNDLE) as archive:
    archive.extractall(PROJECT)
os.chdir(PROJECT)
assert (PROJECT / 'src/estimation/finetune_pusch.py').is_file()
print('Thư mục làm việc:', Path.cwd())
```

Nếu đã giải nén nhưng bị đổi thư mục làm việc, chỉ cần chạy:

```python
%cd /content/pusch_project
```

Giữ cấu trúc Drive như sau, không thêm một thư mục `pusch_project` bao ngoài
các file trong ZIP:

```text
MyDrive/PUSCH/
├── pusch_payload_colab_bundle.zip
└── data/pusch_payload_full/
    ├── train_rb006_part0001.h5
    ├── ...
    ├── val_rb006_part0001.h5
    └── test_rb006_part0001.h5
```

Tải cả thư mục `data/pusch_payload_full` từ máy local lên Drive sau khi MATLAB
sinh xong. Giữ nguyên tên các shard train/val/test; chỉ tải `.h5` hoàn chỉnh,
không tải `.partial`. Các file `.h5` được đọc trực tiếp, không giải nén thêm.
Trong cell cấu hình của notebook, để train tập lớn, đặt:

```python
DATA_SOURCE = Path('/content/drive/MyDrive/PUSCH/data/pusch_payload_full')
```

Notebook copy thư mục này vào `/content/pusch_project/data/pusch_payload_full`
trước khi train. Ổ `/content` là tạm thời và có thể mất khi runtime bị reset;
giữ bundle, dữ liệu gốc và kết quả sao lưu trên Drive. Khi dùng runtime mới,
chạy lại các cell cài đặt, mount Drive, giải nén và cấu hình trước các cell train.

Nếu đã copy dữ liệu vào `/content/pusch_project` rồi mới upload thêm shard lên
Drive, bản local không tự đồng bộ thêm. Hãy copy các shard bổ sung hoặc dùng
runtime mới trước khi chạy tiếp, và kiểm tra tập dữ liệu đã đầy đủ.

Notebook mặc định chạy hai nhánh, cùng dữ liệu và seed:

| Nhánh | Teacher | Student |
|---|---|---|
| `payload_only` | Fine-tune, metadata đúng | Fine-tune từ student gốc, KD teacher nhánh này |
| `metadata_robust` | Fine-tune, 50% mẫu có metadata lỗi | Fine-tune từ student gốc, KD teacher nhánh này |

Teacher LR=1e-4, student LR=5e-5, student KD weight=0.1, early stopping patience=5.
Có thể tắt nhánh đối chứng bằng `RUN_ABLATION=False` khi cần tiết kiệm thời gian.
Đổi batch từ 32 xuống 16/8 nếu GPU hết bộ nhớ. Các batch gom mẫu cùng RB,
không resize/interpolate tensor để trộn RB. Input `[B,7,12*RB,2]`, output
`[B,2,12*RB,14]`; huấn luyện trực tiếp toàn bộ allocation.

## Các lệnh chạy thủ công trong Colab

Các cell dưới đây dùng nhánh `metadata_robust`. Chạy theo thứ tự, sau khi mount
Drive và giải nén theo phần trên. Đây là cách chạy thay cho các cell train của
notebook; không chạy cả hai cách vào cùng thư mục output. Các dòng bắt đầu `!`
hoặc `%` là cú pháp cell Colab, không phải cú pháp Python trong file `.py`.

### 1. Cài thư viện và chọn thư mục project

```python
%cd /content/pusch_project
%pip install -q "numpy<3" h5py matplotlib pandas onnx onnxruntime

from pathlib import Path
from datetime import datetime
import os
import shutil
import torch

assert Path('src/estimation/finetune_pusch.py').is_file()
assert torch.cuda.is_available(), 'Chọn Runtime → Change runtime type → GPU.'
print('GPU:', torch.cuda.get_device_name(0))

source = Path('/content/drive/MyDrive/PUSCH/data/pusch_payload_full')
assert source.is_dir(), 'Chưa upload thư mục dữ liệu lên Drive.'
shutil.copytree(source, 'data/pusch_payload_full', dirs_exist_ok=True)
os.environ['PUSCH_DATA'] = 'data/pusch_payload_full'
os.environ['PUSCH_EPOCHS'] = '20'
# Thư mục mới mỗi lần chạy; checkpoint gốc được giữ nguyên.
run_name = 'manual_' + datetime.now().strftime('%Y%m%d_%H%M%S')
os.environ['PUSCH_RUN'] = 'artifacts/colab_runs/' + run_name
Path(os.environ['PUSCH_RUN']).mkdir(parents=True, exist_ok=False)
print('Data:', os.environ['PUSCH_DATA'], 'Output:', os.environ['PUSCH_RUN'])
```

### 2. Kiểm tra dữ liệu và augmentation

```python
!python src/data/sanity_check_siso_h5.py "$PUSCH_DATA" --histogram-output "$PUSCH_RUN/ls_histogram.png"
```

Chỉ tiếp tục nếu kiểm tra thành công. Có thể xem các tham số CLI bằng:

```python
!python src/estimation/finetune_pusch.py train --help
```

### 3. Fine-tune teacher

```python
!python src/estimation/finetune_pusch.py train \
    --initialize-from artifacts/models/best.pt \
    --train "$PUSCH_DATA/train*.h5" --val "$PUSCH_DATA/val*.h5" \
    --output-dir "$PUSCH_RUN/teacher" \
    --epochs "$PUSCH_EPOCHS" --patience 5 --batch-size 32 --device cuda \
    --learning-rate 1e-4 --metadata-error-probability 0.5 --seed 2026
```

### 4. Fine-tune student bằng teacher mới

```python
!python src/estimation/finetune_pusch.py train \
    --initialize-from artifacts/models/best_student.pt \
    --teacher "$PUSCH_RUN/teacher/best.pt" --distill-weight 0.1 \
    --train "$PUSCH_DATA/train*.h5" --val "$PUSCH_DATA/val*.h5" \
    --output-dir "$PUSCH_RUN/student" \
    --epochs "$PUSCH_EPOCHS" --patience 5 --batch-size 32 --device cuda \
    --learning-rate 5e-5 --metadata-error-probability 0.5 --seed 2026
```

Nếu GPU hết bộ nhớ, giảm `--batch-size 32` xuống `16` hoặc `8`.
Mỗi thư mục teacher/student có `best.pt`, `latest.pt`, `metrics.jsonl`.
`best.pt` có thể vẫn là weights khởi tạo nếu validation không cải thiện.

### 5. So sánh model gốc và fine-tune trên test

```python
!python src/estimation/finetune_pusch.py evaluate \
    --checkpoint artifacts/models/best.pt artifacts/models/best_student.pt \
        "$PUSCH_RUN/teacher/best.pt" "$PUSCH_RUN/student/best.pt" \
    --test "$PUSCH_DATA/test*.h5" \
    --output "$PUSCH_RUN/comparison.csv" --batch-size 32 --device cuda
```

Lệnh đánh giá metadata đúng, SNR lệch ±3/±6 dB và Doppler giữ ở 70 Hz,
tách riêng sáu RB. Xem bảng kết quả trong cell:

```python
import pandas as pd
results = pd.read_csv(Path(os.environ['PUSCH_RUN']) / 'comparison.csv')
display(results[['checkpoint', 'rb', 'case', 'samples', 'nmse_db', 'ls_nmse_db']])
```

### 6. Xuất ONNX và đo inference trực tiếp

```python
!python src/estimation/finetune_pusch.py export \
    --checkpoint "$PUSCH_RUN/student/best.pt" \
    --test "$PUSCH_DATA/test*.h5" \
    --output "$PUSCH_RUN/best_student_pusch.onnx"
```

Lệnh export kiểm tra parity với PyTorch ở sáu RB, rồi đo ONNX Runtime CPU.
Xem thời gian chạy và sai khác trong contract:

```python
import json
contract_path = Path(os.environ['PUSCH_RUN']) / 'best_student_pusch.contract.json'
contract = json.loads(contract_path.read_text())
display(pd.DataFrame(contract['onnx_cpu_latency']))
print('Max parity error:', max(row['max_abs_error'] for row in contract['onnx_parity']))
```

### 7. Sao lưu kết quả lên Drive

Chạy cell này sau mỗi bước train để checkpoint được giữ trên Drive, rồi chạy
lại sau evaluate/export để lưu cả CSV, ONNX và contract:

```python
output = Path(os.environ['PUSCH_RUN'])
backup = Path('/content/drive/MyDrive/PUSCH/runs') / output.name
shutil.copytree(output, backup, dirs_exist_ok=True)
print('Đã sao lưu:', backup)
```

Các cell `!python` không tự dừng notebook khi lệnh báo lỗi: kiểm tra output và
checkpoint trước khi chạy bước tiếp theo. Notebook chính dùng
`subprocess.check_call` để dừng ngay khi một bước lỗi.

Để chạy đối chứng `payload_only`, thực hiện một run riêng, đổi
`--metadata-error-probability 0.5` thành `0` ở cả teacher và student, và vẫn
khởi tạo từ hai checkpoint gốc. Notebook chính đã tự chạy cả hai nhánh và vẽ
biểu đồ từng RB; dùng notebook nếu muốn luồng so sánh đầy đủ tự động.

## Metadata sai cụ thể

Trong nhánh robust, 50% mẫu giữ metadata đúng. 50% còn lại chia đều:
SNR sai, Doppler sai, hoặc cả hai. SNR cộng một giá trị trong {-6,-3,+3,+6} dB,
clip về [-5,30] dB trước khi normalize. Doppler dùng một giá trị khác trong
{0,5,30,70,100,300} Hz để mô phỏng giả thuyết cũ. Đây là augmentation metadata,
không phải nhãn Doppler lịch sử đo được. Bốn feature LS/SRS, tuổi SRS, waveform,
noise đã sinh và target giữ nguyên. Teacher/student KD nhận **cùng input sai**.

Validation dùng corruption cố định, độc lập RNG train; chọn `best.pt` bằng NMSE
trung bình của hỗn hợp metadata đúng/sai, đồng thời ghi clean NMSE. Weights khởi
tạo cũng là ứng viên, tránh mất một checkpoint tốt hơn sau fine-tune.

## Đánh giá và xuất

Test so sánh checkpoint gốc, payload-only và robust trên cùng waveform/target,
theo từng RB, với metadata đúng, SNR -6/-3/+3/+6 dB và Doppler giữ ở 70 Hz.
Trường hợp Doppler thật 70 Hz vẫn giữ 70 Hz và được tính trong trung bình.
Notebook vẽ sáu panel tương ứng sáu RB; NMSE dB thấp hơn là tốt hơn.
Test chỉ dùng sau train, không dùng chọn checkpoint. Clean NMSE cần được kiểm tra
để tránh tăng robustness nhưng mất accuracy trong điều kiện đúng metadata.

ONNX FP32 có batch/K động; parity kiểm tra input thật ở cả sáu RB và ba tình
huống metadata. Xuất kèm `.contract.json` chứa hash, kiểm tra parity và latency
ONNX Runtime CPU batch=1 với một thread, 20 warm-up/100 lần đo. Latency Colab
phụ thuộc CPU được cấp; không thay thế đo trên máy triển khai.

Kết quả NMSE chưa chứng minh cải thiện BLER. Sau khi train tập lớn, dùng
`matlab/benchmark_pusch_rb.m` với model/contract mới để đo giải mã trên seed
benchmark độc lập. Chưa bổ sung loss giải mã end-to-end: mục tiêu fine-tune vẫn
là channel NMSE có ground truth; payload thật thay đổi waveform và nhiễu ICI.
