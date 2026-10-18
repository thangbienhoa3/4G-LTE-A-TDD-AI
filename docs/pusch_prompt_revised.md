# Prompt đã chỉnh để thực thi và kiểm chứng được

Bạn là kỹ sư MATLAB/DSP phụ trách framework benchmark LTE TDD uplink SISO.
Thiết kế và triển khai mã thực thi được, không tự tuyên bố “production-ready”
hoặc đạt chứng nhận 3GPP nếu chưa có kết quả kiểm chứng tương ứng.

Mục tiêu: so sánh LS nội suy, LMMSE biết chính xác thống kê PDP/Doppler/noise,
và model student ONNX trên waveform PUSCH có mã hóa UL-SCH và DM-RS. Tham
chiếu TS 36.211/36.212/36.213, profile kênh TS 36.101, FRC TS 36.104 và API
LTE Toolbox đúng phiên bản MATLAB. Dùng lteRMCUL; không giả định lteRMCOpt tồn tại.

Giới hạn ban đầu: SISO, normal CP, một codeword/layer, TDD config 0, QPSK,
rate mục tiêu 1/3, không UCI/retransmission/HARQ combining. Một trial là
một frame 10 ms, có noisy SRS ở UL sf2 và một TB PUSCH mới ở UL sf3; các UL
khác idle. Xác minh lịch SRS native; sf3 không phải cell-SRS occasion.

Tập trung tất cả settings trong một master config. Sweep 5/10/20 MHz
(25/50/100 RB), EPA/EVA/ETU, Doppler 5/70/300 Hz và SNR -5:5:30 dB. Nêu rõ
tổ hợp stress test khác với test case conformance tiêu chuẩn. SNR tham chiếu
unit-power occupied RE, trước instantaneous fading, với đúng FFT noise scaling.

Một private fading seed/trial, payload và AWGN streams tách riêng. Training,
validation và test seed phải không giao nhau; bảo vệ cả teacher/student
lineage. Nếu model không có manifest thực tế, ghi declared_unverified và
không khẳng định zero leakage. Ví dụ test seeds 5000–6000. Mỗi SNR/scenario
dùng đúng cùng noisy received grid, SRS, payload, timing/noise cho cả ba
pipeline; không tái tạo channel riêng bên trong estimator.

LMMSE được phép biết PDP, Doppler và noise variance, không được nhận H_true
hoặc path gains tức thời. Có thể nhận past SRS giống student. Dùng cấu trúc
covariance tiết kiệm bộ nhớ và mô tả rõ giả định WSSUS/Jakes/diagonal RE.
Không gọi LMMSE này là upper bound tuyệt đối cho ICI/finite-GMEDS waveform.
Ground truth LTE Toolbox chỉ dùng chấm điểm. LS dùng hai DM-RS; công bố
khác biệt thông tin khai thác giữa LS và hai pipeline còn lại.

ONNX phải có contract kiểm tra hash, tên/thứ tự đặc trưng, dtype, layout,
normalization, output scaling, pilot/symbol positions và dynamic carrier
dimensions. Với student hiện tại: input [1,7,K,2], output [1,2,K,14]; bảy
features gồm LS real/imag, SRS real/imag, normalized SNR/Doppler/SRS age.
RMS scale chỉ được lấy từ input DM-RS nhận. Không tạo SRS giả bằng truth.
Dùng ONNX Runtime CPU qua Python đã có hoặc MATLAB importer khi khả dụng.
Phải nêu distribution shift từ pilot-only 20-MHz training sang payload
waveform và direct inference trên băng thông nhỏ hơn.

Metrics: per-trial NMSE trên PUSCH data RE, mean NMSE dB và dB(mean linear)
lưu riêng; decoded-payload BER; CRC-based BLER; goodput Mbps dùng successful
payload bits / total frame seconds × 10^-6; lưu thêm active-UL goodput.
Đo warmed estimator latency và toàn pipeline estimator/equalizer/decoder
microsecond/TB, chỉ rõ phần acquisition/setup loại khỏi timing; xoay thứ
tự thuật toán và không tăng sample size bằng timing repeats.

CI 95%: Clopper–Pearson cho BLER theo independent seed/TB; biến đổi BLER CI
thành throughput CI với TB/duration cố định; t CI cho mean per-trial NMSE dB
và latency. BER CP theo total bits chỉ được gọi là nominal iid interval vì
bit coding/fading có tương quan; lưu thêm CI theo tỷ lệ lỗi của từng seed.
Zero-error CP upper bound phải dương; mean CI không được chế tạo khi n<2.

Đầu ra tối thiểu: config_lte_tdd_pusch.m, run_pusch_benchmark.m,
calculate_metrics_ci.m, estimate_channel_onnx.m, plot_benchmark_results.m;
tách transmitter/channel, LS/LMMSE và receiver thành helper files. Lưu raw
per-seed samples, metrics, config, model hash và hình bốn panels/CI. Kiểm tra
noise scaling, noiseless decoding, channel replay/seed pairing, seed leakage
guard, CI endpoints/units và numerical ONNX parity với checkpoint. Chạy
sweep nhỏ bao phủ cả ba bandwidth/profile/Doppler; công bố thực tế kiểm tra
đã chạy và phần chưa kiểm chứng trước khi kết luận.
