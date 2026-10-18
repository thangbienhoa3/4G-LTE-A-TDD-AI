# Kiến trúc thực tế của fine-tune PUSCH

Ngày đối chiếu mã nguồn và checkpoint: **06/10/2026**.

## 1. Fine-tune đang thay đổi điều gì?

Fine-tune hiện tại tiếp tục huấn luyện **mạng ước lượng kênh SISO đã có** bằng
dữ liệu PUSCH có payload và metadata đúng/sai. Mạng được dựng lại từ cấu hình
checkpoint, sau đó nạp toàn bộ weights. Không thêm block hoặc mở rộng channels.

Luồng mặc định trong notebook:

```text
best.pt gốc (teacher) ── fine-tune với channel truth ── teacher/best.pt
                                                           │ frozen reference
best_student.pt gốc ── fine-tune với truth + teacher ── student/best.pt
                                                           │ export
                                              best_student_pusch.onnx
```

Teacher và student là hai model độc lập. Student khởi tạo từ student gốc,
không lấy state_dict của teacher để khởi tạo. Teacher chỉ tham gia loss KD
trong lúc huấn luyện student; triển khai student không cần chạy teacher.

Tất cả tham số học được của model đang fine-tune đều được cập nhật. Không có
LoRA, adapter, freeze backbone hoặc chế độ chỉ train head. Khi train student,
teacher tham chiếu ở `eval()`, `requires_grad_(False)` và forward không gradient.

## 2. Cấu hình xác nhận từ checkpoint

| Thành phần | Teacher | Student |
|---|---|---|
| Checkpoint khởi tạo | `artifacts/models/best.pt` | `artifacts/models/best_student.pt` |
| Class | `SISOChannelEstimator` | `CompactSISOChannelEstimator` |
| Model variant | Nhánh teacher trong loader | `compact_siso_v1` |
| Hidden channels C | 32 | 16 |
| Residual blocks L | 4 | 3 |
| Dilation theo subcarrier | 1, 2, 4, 8 | 1, 2, 4 |
| Dilation theo trục hai pilot | Luôn 1 | Luôn 1 |
| Normalization | `GroupNorm(1, C)` | `BatchNorm2d(C)` |
| Activation | SiLU | ReLU |
| FiLM | 4 Linear riêng, mỗi Linear 3 → 64 | 1 Linear chung 3 → 96 |
| Stem | Conv2d 1×1, 7 → 32 | Conv2d 1×1, 7 → 16 |
| Head | Conv2d 1×1, 64 → 28 | Conv2d 1×1, 32 → 28 |
| Số tham số học được | **21.404** | **5.180** |

Student có khoảng **24,2%** số tham số teacher. Đây là so sánh số tham số,
không phải khẳng định latency giảm cùng tỷ lệ. Các buffers như alpha nội suy
và running statistics của BatchNorm không được tính vào số tham số trên.

Các số này được xác nhận từ checkpoint trong workspace. Nếu dùng
`--initialize-from` với checkpoint khác, loader sẽ lấy kiến trúc từ checkpoint
đó; script fine-tune không ép mọi teacher/student thành đúng cấu hình bảng này.

## 3. Contract input/output

Đặt `B` là batch size, `R` là số RB cấp phát và `K = 12R` là số subcarrier.
Input và target dùng float32, trục theo thứ tự dưới đây:

```text
X : [B, 7, K, 2]    = [batch, feature, subcarrier, pilot position]
Y : [B, 2, K, 14]   = [batch, real/imaginary, subcarrier, OFDM symbol]
```

| Feature index, zero-based | Tên | Giá trị |
|---|---|---|
| 0 | `h_ls_real` | Phần thực của LS ở hai DM-RS |
| 1 | `h_ls_imag` | Phần ảo của LS ở hai DM-RS |
| 2 | `h_srs_real` | Phần thực SRS quá khứ đã nội suy theo tần số |
| 3 | `h_srs_imag` | Phần ảo SRS quá khứ đã nội suy theo tần số |
| 4 | `snr_norm` | `(SNR_dB + 5) / 35` |
| 5 | `doppler_norm` | `Doppler_Hz / 300` |
| 6 | `srs_age_norm` | `(age_ms - 1) / 9` |

DM-RS nằm ở symbol zero-based **3 và 10**, tức symbol 4 và 11 nếu đếm từ 1.
SRS quá khứ là một quan sát theo tần số, được lặp trên hai cột pilot của X.
Metadata scalar cũng được broadcast trên K và hai cột.

| RB R | K | Input | Output |
|---:|---:|---|---|
| 6 | 72 | `[B,7,72,2]` | `[B,2,72,14]` |
| 15 | 180 | `[B,7,180,2]` | `[B,2,180,14]` |
| 25 | 300 | `[B,7,300,2]` | `[B,2,300,14]` |
| 50 | 600 | `[B,7,600,2]` | `[B,2,600,14]` |
| 75 | 900 | `[B,7,900,2]` | `[B,2,900,14]` |
| 100 | 1200 | `[B,7,1200,2]` | `[B,2,1200,14]` |

Không đưa raw waveform, bit payload hoặc codeword trực tiếp vào mạng. Chúng
được sử dụng trong mô phỏng để tạo quan sát LS/SRS và channel truth. Mạng này
không xuất bit, LLR hoặc CRC; nó xuất channel estimate cho bộ thu phía sau.

## 4. Chuẩn hóa trước mạng

Generator tính scale duy nhất từ noisy LS hiện tại:

```text
s = max(sqrt(mean(|H_LS|²)), 1e-8)
H_LS_norm   = H_LS / s
H_SRS_norm  = H_SRS / s
H_truth_norm = H_truth / s
```

Không dùng truth để tính s. Metadata được min-max normalize độc lập theo bảng
feature. SNR là theo RE tham chiếu với công suất kênh kỳ vọng bằng một, không
phải phép đo SNR tức thời sau fading của từng sample.

Model có `FeaturePreprocessor`, nhưng contract `lte_h5_v2` hiện tại dùng
identity transform cho cả bảy feature và output scale nội bộ bằng 1. Nghĩa là
model nhận dữ liệu đã chuẩn hóa, không chia RMS lần nữa trong contract này.
Preprocessor vẫn có phép tính RMS phục vụ các contract khác, không làm thay
đổi ý nghĩa input/output của fine-tune hiện tại.

Khi triển khai, caller cần giữ scale s và khôi phục:

```text
H_hat_physical = s * (Y_hat[:,0,:,:] + j * Y_hat[:,1,:,:])
```

ONNX trả về output chuẩn hóa; phép nhân s thuộc caller/bộ thu.

## 5. Hai nhánh của mỗi model

```text
X [B,7,K,2]
  ├─ LS real/imag ── nội suy hai pilot ────────────────── H_linear [B,2,K,14]
  └─ preprocess → stem → residual blocks + FiLM
       → fold hai pilot → head → reshape/transpose ───── ΔH [B,2,K,14]

Output = H_linear + ΔH
```

### 5.1. Nhánh baseline LS

Với symbol t thuộc 0…13:

```text
alpha(t) = clip((t - 3) / 7, 0, 1)
H_linear(k,t) = (1-alpha(t))*H_LS(k,3) + alpha(t)*H_LS(k,10)
```

Giữa hai pilot dùng nội suy tuyến tính; trước pilot đầu hoặc sau pilot cuối
dùng giá trị pilot gần nhất. Nhánh này không có tham số học được và không dùng
SRS/SNR/Doppler. Vì vậy metadata sai không thay đổi baseline LS khi giữ LS cố định.

### 5.2. Nhánh correction học được

CNN học phần hiệu chỉnh ΔH rồi cộng vào baseline. Đây là residual learning
trên channel estimate. CNN hoạt động trên **K × 2 cột pilot**, sau đó head sinh
14 symbol; không chạy backbone CNN trực tiếp trên grid K × 14.

Constructor khởi tạo head bằng zero và FiLM bằng zero để model mới bắt đầu ở
baseline. Trong fine-tune, state_dict pretrained ghi đè các giá trị khởi tạo
này; head và FiLM không bị reset về zero.

## 6. Teacher: chi tiết từng lớp

Stem là convolution 1×1 với bias, biến `[B,7,K,2]` thành `[B,32,K,2]`.
Mỗi block có dạng sau, với dilation d lần lượt 1/2/4/8:

```text
h [B,32,K,2]
 → GroupNorm(1,32)
 → SiLU
 → depthwise Conv2d 3×3, 32→32, groups=32,
      dilation=(d,1), padding=(d,1), stride=1, bias=True
 → pointwise Conv2d 1×1, 32→64, bias=True
 → SiLU
 → pointwise Conv2d 1×1, 64→32, bias=True
 → cộng residual với h
 → FiLM của block
```

Padding giữ nguyên K và hai cột pilot. Depthwise xử lý từng hidden channel
riêng; pointwise trao đổi thông tin giữa channels. Trục kernel thứ hai là hai
**vị trí pilot**, không phải các OFDM symbol liên tiếp cách nhau một symbol.

`GroupNorm(1,32)` chuẩn hóa trên channels và cả hai trục không gian của từng
sample. Nó dùng thống kê từ input ở cả train lẫn eval, không có running mean/var.

### FiLM của teacher

Context lấy trung bình các feature 4/5/6 theo K và hai cột:

```text
c = mean(features[:, context_indices], axes=(K, pilot))  → [B,3]
(gamma_i, beta_i) = Linear_i(c)                         → hai tensor [B,32]
h_i = h_i * (1 + gamma_i[:,:,None,None]) + beta_i[:,:,None,None]
```

Có bốn Linear độc lập `3 → 64`. FiLM được áp dụng **sau** phép cộng residual.
SNR/Doppler/age đồng thời đi vào stem qua bảy feature và đi vào FiLM qua context.

### Head của teacher

```text
Hidden                         [B,32,K,2]
Cat pilot 0 và pilot 1 theo C   [B,64,K,1]
Conv2d 1×1, 64→28              [B,28,K,1]
Squeeze + reshape              [B,2,14,K]
Transpose                      [B,2,K,14]
```

28 output channels bằng `2 thành phần complex × 14 symbol`. Phép fold không
phải average hai pilot: giữ cả hai quan sát dưới dạng hai nhóm channels.

## 7. Student: các điểm khác biệt thực sự

Stem biến `[B,7,K,2]` thành `[B,16,K,2]`. Mỗi block, với d = 1/2/4:

```text
h [B,16,K,2]
 → depthwise Conv2d 3×3, 16→16, groups=16,
      dilation=(d,1), padding=(d,1), bias=False
 → BatchNorm2d(16)
 → ReLU
 → pointwise Conv2d 1×1, 16→32, bias=True
 → ReLU
 → pointwise Conv2d 1×1, 32→16, bias=True
 → cộng residual với h
 → FiLM của block
```

Thứ tự normalization khác teacher: student đặt BatchNorm **sau depthwise**;
teacher đặt GroupNorm **trước depthwise**. Student không phải chỉ giảm số
channels và số block của một module y hệt teacher.

Trong train, BatchNorm dùng thống kê batch và cập nhật running mean/var. Trong
eval/export, nó dùng running statistics. Fine-tune student cập nhật cả các
tham số học được lẫn running statistics; nhánh teacher tham chiếu không cập nhật.

FiLM của student là một Linear chung `3 → 96`, với `96 = 3 blocks × 2 × 16`:

```text
c [B,3] → Linear → [B,96] → reshape [B,3,2,16]
                                      │ mỗi block lấy gamma/beta riêng
                                      └→ h*(1+gamma)+beta
```

Sau ba block, fold thành `[B,32,K,1]`, head `32 → 28`, rồi reshape/transpose
giống teacher để tạo correction `[B,2,K,14]`.

Mã student có utility fold BatchNorm vào depthwise convolution. Tuy nhiên
`finetune_pusch.py export` hiện gọi export model ở eval trực tiếp, không gọi
`fused_for_inference()`. Backend có thể tối ưu graph; không nên mô tả script
này là đã chủ động fuse BatchNorm bằng utility đó.

## 8. Phân rã số tham số và phạm vi tần số

| Nhóm tham số | Teacher | Student |
|---|---:|---:|
| Stem | 256 | 128 |
| Một residual block, gồm normalization | 4.576 | 1.248 |
| Tất cả residual blocks | 18.304 | 3.744 |
| FiLM | 1.024 | 384 |
| Head | 1.820 | 924 |
| Tổng | **21.404** | **5.180** |

Chuỗi depthwise 3×3 cho receptive field tần số danh nghĩa:

```text
Teacher: 1 + 2*(1+2+4+8) = 31 subcarrier
Student: 1 + 2*(1+2+4)   = 15 subcarrier
```

Đây chỉ là receptive field của đường convolution, không phải giới hạn tuyệt
đối mọi phụ thuộc của model. GroupNorm của teacher dùng toàn bộ không gian của
sample; BatchNorm student trong train dùng thống kê batch/không gian; context
FiLM lấy spatial mean. Vì vậy không thể khẳng định toàn bộ mạng teacher chỉ
phụ thuộc đúng 31 subcarrier. Trong eval, BatchNorm student dùng statistics cố định.

## 9. Dữ liệu PUSCH và cách trộn RB

Generator dùng cell 100 RB/20 MHz, cấp phát PUSCH liên tục ở giữa cell, normal
CP, TDD config 0. UL-SCH/QPSK, I_TBS=6, RV=0; SRS ở subframe 2 và PUSCH ở
subframe 3, age=1 ms. Profile EPA/EVA/ETU, Doppler 0/5/30/70/100/300 Hz.

70% mẫu lấy SNR đều trong 0–10 dB; phần còn lại giữ lịch phủ -5…30 dB. Tổng tỷ
lệ kỳ vọng trong vùng 0–10 dB khoảng 79%. Payload là bit ngẫu nhiên được mã hóa
và truyền qua mô phỏng LTE, không phải dữ liệu thu ngoài thực địa.

`FullBandBatchSampler` gom các mẫu cùng K vào mỗi batch. Các batch của RB khác
nhau xen kẽ trong epoch; không pad hoặc resize để ép 6 RB thành 100 RB.
Shard từ cùng trajectory không đi qua cả train lẫn validation.

Checkpoint gốc ghi cấu hình crop 300 và overlap 48. Script fine-tune mới forward
toàn bộ allocation và lưu `chunk_size=0`, `chunk_overlap=0`. Đây là thay đổi
cách sử dụng mạng và phân phối dữ liệu, không phải thêm lớp vào mạng.

## 10. Metadata augmentation

Với xác suất lỗi p=0,5 theo notebook:

| Nhóm mẫu, kỳ vọng | Tỷ lệ |
|---|---:|
| Giữ metadata đúng | 50% |
| Chỉ sai SNR | 16,67% |
| Chỉ sai Doppler | 16,67% |
| Sai cả hai | 16,67% |

SNR cộng một offset chọn đều từ {-6,-3,+3,+6} dB, clip về [-5,30], rồi normalize.
Doppler chọn đều một trong năm giá trị khác giá trị thật trên grid
{0,5,30,70,100,300} Hz. Đây là giả thuyết cũ mô phỏng bằng augmentation; không
có nhãn Doppler quá khứ đo được hoặc một bộ nhớ recurrent trong mạng.

HDF5 lưu metadata đúng. Corruption được thực hiện online trên bản sao input;
feature 0…3, age, target và waveform/noise đã sinh giữ nguyên. Trong KD,
teacher và student nhận **cùng một input corrupted**.

Script hiện không gọi phase augmentation, không sinh lại waveform mỗi epoch
và không thay đổi nhãn theo metadata bị làm sai.

## 11. Loss và gradient

NMSE được tính riêng từng sample bằng FP32:

```text
NMSE(A,B) = mean((A-B)²) / max(mean(B²), 1e-8)
```

Mean lấy qua real/imaginary, K và 14 symbol; hai thành phần thực/ảo cùng biểu
diễn lỗi complex. Sau đó lấy trung bình NMSE theo sample trong batch.

### Teacher fine-tune

```text
L_teacher = mean_batch NMSE(Teacher(X_corrupted), Y_truth)
```

Không cần model tham chiếu khác khi fine-tune teacher.

### Student fine-tune với KD

```text
T = Teacher_finetuned(X_corrupted), không gradient
S = Student(X_corrupted)

L_student = (1-w)*mean NMSE(S,Y_truth) + w*mean NMSE(S,T)
```

Notebook dùng `w=0,1`: 90% loss truth và 10% loss KD. Đây là weight kết hợp
loss, không phải đảm bảo 90% gradient hoặc thông tin đến từ truth.
Hạng KD chuẩn hóa theo công suất đầu ra teacher T, không dùng cùng mẫu số
truth của hạng đầu. CLI mặc định `--distill-weight=0`; cần truyền 0,1 rõ ràng
để chạy như notebook. Nếu w=0 thì student học trực tiếp truth.

Loss không gồm BCE, cross-entropy, BER, BLER, LLR hay CRC. PUSCH có payload giúp
quan sát mô phỏng sát đường benchmark hơn; chưa tạo một neural decoder
end-to-end. Hiệu quả giải mã cần được xác nhận bằng benchmark bộ thu sau train.

## 12. Quy trình tối ưu và chọn checkpoint

| Thiết lập trong luồng notebook | Giá trị |
|---|---|
| Optimizer | AdamW mới, toàn bộ tham số model đang học |
| Weight decay | 1e-4 |
| LR teacher | 1e-4 |
| LR student | 5e-5 |
| Batch size tập lớn | 32, có thể giảm 16/8 |
| Epoch tối đa tập lớn | 20 |
| Clip global gradient norm | 1,0 |
| Scheduler | ReduceLROnPlateau, factor=0,5, patience=2 |
| Early stopping | 5 epoch validation liên tiếp không cải thiện |
| Validation | Sau mỗi epoch, mixed và clean |
| AMP | Float16 autocast + GradScaler khi chạy CUDA |
| Loss/NMSE | Tính FP32 |

Validation mixed dùng generator RNG riêng seed 1729, reset mỗi lần đánh giá;
với cùng loader/batch size và thứ tự mẫu thì corruption được lặp lại, tách khỏi
RNG train. Clean validation dùng metadata đúng trên cùng tập dữ liệu.

`val_mixed_nmse` điều khiển scheduler, best checkpoint và early stopping.
`val_clean_nmse` được theo dõi nhưng không phải điều kiện độc lập để chọn best.
Mixed NMSE tốt hơn không tự đảm bảo clean NMSE hoặc BLER tốt hơn.

Weights khởi tạo được đánh giá trước epoch đầu và lưu như ứng viên `best.pt`
với epoch nội bộ -1, hiển thị là epoch 0. Nếu mọi epoch mới kém hơn, best vẫn
giữ weights gốc; latest vẫn chứa weights sau epoch vừa chạy.

Script khởi tạo optimizer/scheduler mới khi fine-tune. Các checkpoint do script
này lưu không có optimizer, scheduler, scaler hoặc RNG state để resume training
chính xác giữa các phiên; `latest.pt` chỉ có thể dùng để khởi tạo một run mới.
Resume shard của MATLAB là cơ chế sinh dữ liệu riêng, không phải resume optimizer.

## 13. Đầu ra và triển khai

Sau train: `best.pt`, `latest.pt`, `metrics.jsonl`. Checkpoint lưu weights,
cấu hình, feature spec/fingerprint, epoch, best NMSE và thông tin truy xuất
nguồn như hash dữ liệu/checkpoint/teacher và seed train/validation.

Sau evaluate: `comparison.csv`, tách theo RB, metadata case và checkpoint.
Sau export: ONNX FP32, opset 17 và `.contract.json`. Batch B và K động; feature
axis 7, hai pilot và 14 symbol giữ cố định. Export kiểm tra parity bằng mẫu
thật ở sáu RB và ba case metadata, tổng 18 trường hợp. Contract lưu kết quả
parity và latency ONNX Runtime CPU batch 1 với một thread.

Chỉ cần model student, preprocessing đúng contract và scale LS trong đường
inference. FiLM vẫn dùng metadata tại inference; augmentation không xuất thành
một bước ngẫu nhiên trong ONNX. Metadata sai được dùng khi train để mạng học
cách xử lý input không đáng tin cậy hơn.

## 14. Đối chiếu và giới hạn xác minh

Trong lần viết tài liệu này, đã nạp trực tiếp hai checkpoint gốc và kiểm tra:

- Cấu hình, số tham số, stem/head, dilation và kích thước các Linear FiLM.
- Forward của cả teacher và student ở RB 6/15/25/50/75/100; tất cả trả về đúng
  `[1,2,12*RB,14]`. Đây là kiểm tra shape, không đo accuracy bằng input ngẫu nhiên.
- Thứ tự operator, loss, gradient, metadata augmentation và export bằng mã nguồn.

Không kiểm tra được checkpoint fine-tune riêng đang nằm trên phiên Colab của
người dùng trong lần này; không suy diễn accuracy/BLER từ bảng kiến trúc.
Tài liệu mô tả implementation hiện tại, không phải đề xuất một model mới.

## 15. Các file nguồn

- [Teacher và NMSE](../src/estimation/channel_model.py).
- [Student, BatchNorm và FiLM chung](../src/estimation/compact_channel_model.py).
- [Dựng kiến trúc từ checkpoint](../src/estimation/channel_ops.py).
- [Contract và dilation](../src/estimation/channel_contract.py).
- [Fine-tune, metadata augmentation, đánh giá và export](../src/estimation/finetune_pusch.py).
- [Batch sampler theo kích thước allocation](../src/estimation/subband.py).
- [Dataset loader](../src/data/channel_data.py).
- [Generator LTE/PUSCH](../matlab/generate_siso_channel_data.m).
- [Notebook Colab](../notebooks/pusch_payload_finetune_colab.ipynb).
- [Hướng dẫn chạy](pusch_finetune_colab.md).
