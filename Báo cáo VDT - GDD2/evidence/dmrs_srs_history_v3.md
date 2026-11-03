# Mô hình V3: DMRS + SRS tùy chọn, không SRS age

Cập nhật trực tiếp ngày **19/10/2026**, branch `codex/dmrs-srs-v3`.
Thiết kế age/history cũ được thay theo yêu cầu người dùng; lịch sử mã nguồn
và kết quả trước thay đổi có trong Git tới commit `19d02af`.
Không tạo module, class, notebook hay tài liệu V4 mới.

## Hành vi hiện tại

- Luôn nhận LS DMRS tại symbol **3 và 10, zero-based**, Re/Im, noise variance,
  channel power estimation và Doppler.
- Nếu receiver gắn một SRS với mẫu PUSCH, dùng các RE thực đo và mask tương ứng.
- Nếu không có SRS, đặt mask 0. Toàn bộ nhánh SRS bị gate về 0, DMRS không bị
  sửa hoặc lấy từ mẫu khác. Mạng vẫn ước lượng kênh qua đường DMRS-only.
- Không nhận SRS age, không có decay theo age, không ghép SRS từ hàng/quỹ đạo
  khác và không có trục history. Doppler vẫn là input đã thống nhất trước đó.

## Contract và tensor

```text
dmrs    float32 [B,R,4,2,K] : Re, Im, noise_variance, channel_power_est
srs     float32 [B,R,5,K]   : Re, Im, mask, noise_variance, channel_power_est
doppler float32 [B,1]       : Hz
output  float32 [B,R,2,K,14]: Re/Im kênh, cùng đơn vị đã normalize
```

Mask là nhị phân theo RE; kênh đo bằng 0 với mask 1 khác việc không có phép đo.
Mask nhân vào cả Re/Im và log-power/log-noise trong forward. Vì vậy giá trị
đệm ở vị trí mask 0 không được ảnh hưởng đầu ra. ONNX luôn nhận tensor SRS;
trường hợp thiếu SRS truyền zeros, không cần tạo một model ONNX khác.

Contract tên `lte_dmrs_optional_srs_v3`, revision
`no_age_single_associated_srs`; fingerprint được cập nhật trong
`configs/dmrs_srs_history_v3.json` và ONNX/checkpoint. Loader từ chối checkpoint
age/history cũ; đây là thay đổi shape có chủ đích, không tái diễn giải weights
age như feature mới. Tên file/class lịch sử được giữ để sửa trực tiếp V3.

Cùng một RMS từ noisy DMRS trên mỗi sample/Rx được dùng cho LS, SRS và target;
noise/power chia RMS bình phương. Channel power tính từ observation:
`max(mean_K(abs(LS)^2)-mean_K(noise),0)`, riêng hai DMRS và riêng SRS đo được.
Noise là **total complex variance**, không phải variance từng nhánh I/Q.
Dữ liệu hiện tại dùng noise/Doppler mô phỏng biết trước; chưa thay bằng estimator
receiver có sai số. Không tạo feature từ channel truth.

## Kiến trúc và độ phức tạp

Vẫn 16 channels, 3 compact residual blocks, BatchNorm/ReLU, FiLM và residual
head trên baseline nội suy hai DMRS. Stem 10 features; FiLM dùng thống kê
noise/power DMRS, Doppler và mask coverage của SRS. Không còn pooling history.

- **5.324 tham số học**, so với 5.340 của V3 age/history cũ.
- Conv/Linear MAC: `8224*K + 384`, batch=Rx=1.
- K=300: **2.467.584 MAC**, quy ước hai FLOPs/MAC là 4.935.168 FLOPs.
- Input float32: `4*B*R*K*(8+5) + 4*B` byte; không gồm target/buffers.
- Ví dụ B=R=1, K=300: **15.604 byte** input.
- MAC không đếm activation, normalization, elementwise, packing hoặc memory
  traffic. Latency phải đo thực tế, không suy từ số tham số.

Các số tham số và MAC đã đối chiếu bằng forward hooks Conv2d/Linear.

## Chắt lọc tri thức từ best.pt

Teacher `artifacts/models/best.pt` được dựng bằng loader contract gốc,
`eval()` và `requires_grad_(False)`, đối chiếu output với `best.onnx`.
Teacher giữ SNR/age theo contract v2 **chỉ trong training**, được người dùng
xác nhận; student và ONNX mới hoàn toàn không có age. Teacher không được
export vào student.

Khởi tạo V3 từ weights tương thích của `best_student.pt`; giữ blocks/head và
LS/SRS/Doppler, bỏ weights SNR/age. Không nạp lại checkpoint V3 age cũ vào
contract mới. Loss regression trên từng sample, cùng scale:

```text
L_truth = ||H_student - H_true||² / max(||H_true||², epsilon)
L_KD    = ||H_student - stop_gradient(H_teacher)||² / max(||H_true||², epsilon)
L_total = mean(L_truth + lambda_KD * L_KD)  # hiện chọn lambda_KD=0.1
```

Teacher cache hai trường hợp trên **train split**: có SRS và không có SRS.
Khi student bị che SRS, teacher cũng nhận Re/Im SRS=0 và age_norm=0; không
ép student bắt chước một teacher đang biết SRS mà student không có.
Target teacher v2 được đổi về đúng đơn vị normalization của student.
Teacher cache FP32 ở CPU, chuyển từng batch sang T4; không forward teacher
lặp lại mỗi epoch. Không có gradient cập nhật weights hoặc buffers teacher.

Train che SRS với xác suất 50%. Chọn checkpoint bằng trung bình **truth NMSE
validation có SRS và không có SRS**, không chọn bằng KD loss hoặc test.
Có lượt đối chứng KD weight 0 và hai ứng viên KD 0,3/0,1 với cùng
initialization, seed, lịch LR, dropout và ngân sách; chọn 0,1 trong hai
ứng viên KD theo validation. Đối chứng không KD vẫn nhỉnh hơn trên balanced
validation, nên chưa kết luận KD cải thiện tổng thể. Kết quả theo từng chế độ và
chi phí xem [báo cáo waveform](dmrs_srs_v3_waveform_transfer.md).

## Kiểm chứng

Các test hiện có được sửa trực tiếp, bao gồm: contract không age; từ chối
shape/fingerprint cũ; chỉ dùng SRS cùng hàng; thay đổi metadata age không đổi
input student; masked values không ảnh hưởng output; DMRS không bị mutate;
phân biệt missing SRS với measured-zero; batch trộn có/không SRS độc lập từng
sample; scale/noise/power; không dùng target; teacher freeze và cache matching;
loss KD đúng mẫu số, stop-gradient; train smoke; dynamic B/R/K ONNX/parity.

File kết quả và notebook hiện có được cập nhật tại chỗ. Không thay
`best_student.onnx`, `best.onnx` hoặc `best.pt` gốc. Phạm vi hiện tại là SISO,
một transmit port không precoding, normal CP, allocation liên tục.
