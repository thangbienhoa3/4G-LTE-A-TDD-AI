# Xác minh framework PUSCH — 03/10/2026

Môi trường: MATLAB R2025a, LTE Toolbox; Python 3.12.10, NumPy 1.26.4,
ONNX Runtime 1.30.0, CPUExecutionProvider, Matplotlib 3.11.2. Python chạy OutOfProcess khi
được gọi từ MATLAB. Runtime trong tiến trình MATLAB từng gặp heap corruption;
framework mặc định tách tiến trình để tránh xung đột native library.
Một lỗi native khác xuất hiện khi render hàng loạt PNG trong phiên inference,
sau khi toàn bộ dữ liệu số đã lưu và 22/27 hình đã xuất. Renderer MATLAB
riêng cũng treo sau một số hình. Framework hiện mặc định dùng Matplotlib Agg
trong tiến trình Python ẩn để xuất hình từ CSV, không load ONNX. Renderer này
đã xuất thành công đủ 27 hình vào `acceptance_sweep/python_figures/` mà không
chạy lại mô phỏng. Native MATLAB renderer vẫn là một tùy chọn có giới hạn trên
máy hiện tại. Không coi các phiên bị native crash/treo là kiểm tra đã qua.

## Kiểm tra đã qua

**MATLAB: 5/5 acceptance tests** trong `matlab/test_pusch_benchmark.m`:

- Clopper–Pearson tại zero/all errors và đổi đơn vị goodput frame/UL.
- Student-t đối chiếu giá trị t(.975, df=2), phân biệt mean dB và dB(mean).
- Test seed giao training bị chặn trước khi load ONNX.
- Static noiseless EPA ở 25/50/100 RB: LS khớp perfect estimate, receiver
  không lỗi bit/CRC; payload/kênh replay đúng seed, kênh giữ nguyên giữa SNR,
  seed khác tạo kênh khác; AWGN RE power đúng scale FFT.
- LMMSE low-rank khớp phép tính Wiener bằng covariance dense độc lập, có
  noisy past SRS với pilot magnitudes khác nhau.

**Python: 3/3 integration tests** trong `tests/test_pusch_onnx_runtime.py`:
layout MATLAB-flat/NCHW/output restoration ở K=300/600/1200; từ chối NaN
input; từ chối model hash không khớp.

**ONNX/PyTorch parity:** cùng checkpoint student và random float32 inputs
ở K=300,600,1200; max absolute output difference tại mỗi kích thước là
7.152557373046875e-7, nhỏ hơn ngưỡng 1e-5. Đây là kiểm tra numerical export,
không phải xác nhận model generalization trên LTE payload.

**Sweep MATLAB end-to-end:** 5/10/20 MHz × EPA/EVA/ETU × 5/70/300 Hz ×
SNR 0/20 dB × seeds 5000/5001/5002, ba pipeline LS/LMMSE/ONNX. Có 54 điểm
scenario/SNR, 162 trial và 486 kết quả pipeline. `summary.csv` có 162 dòng;
mọi metric hữu hạn, mỗi dòng có n=3, các CI bao quanh point estimate,
và mọi BLER CP upper bound đều dương, kể cả zero-error rows.

Kết quả: `artifacts/results/pusch_benchmark/acceptance_sweep/results.mat`,
`summary.csv`, `config.json` và các PNG theo từng scenario.

## Cách diễn giải

Đây là xác minh triển khai và đường phát/thu thực tế, không phải báo cáo
performance đủ lực thống kê. Ba seed tạo CI rất rộng; khoảng t latency
có thể vượt xuống dưới 0 do xấp xỉ trên sample nhỏ. Không chọn model hoặc
tuyên bố ưu thế có ý nghĩa thống kê từ sweep này.

Chưa chạy full sweep mặc định (216216 trial với 1001 seed/điểm). Chưa có
dataset lineage đầy đủ của teacher/student, nên tình trạng leakage vẫn là
`declared_unverified`. Các khác biệt SRS/metadata giữa pipeline, giả định
LMMSE WSSUS/diagonal RE, distribution shift của student và latency giao tiếp
MATLAB/Python được mô tả trong `docs/pusch_benchmark.md`. Các kiểm tra này
không thay thế chứng nhận conformance 3GPP hoặc bảo đảm thời gian thực.
