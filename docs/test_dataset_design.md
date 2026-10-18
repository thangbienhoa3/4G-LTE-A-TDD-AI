# Thiết kế bộ test độc lập cho LTE-Advanced TDD

## 1. Phạm vi và kết luận sau khi đọc đồ án

Checkpoint `best.pt` là bộ ước lượng kênh SISO uplink, không phải một bộ
equalizer hoàn chỉnh. Mô hình nhận tensor `[N, 7, 1200, 2]` gồm LS tại hai
PUSCH DM-RS, SRS đã nội suy, SNR, Doppler và tuổi SRS; đầu ra là đáp ứng kênh
phức `[N, 2, 1200, 14]`. Checkpoint dùng 32 kênh, 4 residual blocks, FiLM,
crop 300 subcarrier và overlap 48.

Kết quả kiểm tra lại trên 1.500 mẫu `data/siso_h5/test_part0001.h5`:

| Chỉ số | Giá trị |
|---|---:|
| Best validation NMSE | -16,8846 dB |
| Test NMSE | -16,5310 dB |
| Linear-LS test NMSE | -2,6294 dB |
| Gain so với linear LS | 13,9016 dB |

Khoảng cách validation-test chỉ khoảng 0,35 dB, nên chưa thấy overfitting theo
seed trong phân phối đang có. Tuy nhiên đây vẫn là kiểm thử IID vì cả train,
validation và test đều dùng cùng implementation, cùng mô hình kênh và cùng
không gian tham số.

Các giới hạn của bộ test hiện tại:

- Chỉ có uplink SISO 1x1, 100 RB, normal CP, TDD configuration 0 và SSC 0.
- Chỉ dùng một cell ID, một cấu hình SRS, full-band PUSCH và perfect timing/CFO.
- EPA/EVA/ETU được ghép chéo với Doppler 0/5/30/100/300 Hz. Nhiều tổ hợp là
  stress test hợp lệ nhưng không phải các tổ hợp propagation chuẩn thường dùng.
- `evaluate_online_3gpp.m` sinh seed mới nhưng vẫn dùng cùng
  `lteFadingChannel`, cùng front end và chỉ cho phép giá trị trong miền train.
- Waveform sinh dữ liệu chỉ chứa pilot. Không có PUSCH data, UL-SCH, decoding
  hoặc HARQ, nên không thể dùng nó để kết luận BER/BLER/throughput của equalizer.
- Nhánh `src/receiver/neural_receiver_core.py` dùng TR 38.901 CDL-C, 30 kHz SCS và LDPC;
  đây là cấu hình gần 5G NR, không nên trộn vào kết luận LTE-Advanced TDD.

## 2. Nguồn chuẩn

Bộ test không nên được mô tả là "dataset do 3GPP phát hành". 3GPP phát hành
tham số, waveform và quy trình conformance; dữ liệu có nhãn phải được sinh từ
các quy trình đó.

Nguồn khóa cho phiên bản đầu tiên:

- 3GPP TS 36.211: physical channels, PUSCH DM-RS, SRS và TDD frame structure.
- 3GPP TS 36.104 Annex A: uplink Fixed Reference Channels (FRC).
- 3GPP TS 36.104 Annex B: AWGN, EPA, EVA, ETU và classical Doppler spectrum.
- 3GPP TS 36.141: phương pháp conformance test phía base station.
- MATLAB LTE Toolbox: implementation tham chiếu cho waveform, channel,
  estimation, MMSE equalization và UL-SCH/PUSCH decoding.

Với checkpoint hiện tại cố định ở 20 MHz/100 RB, các FRC full-band phù hợp để
đánh giá equalizer là A3-7 (QPSK), A4-8 (16QAM) và A5-7 (64QAM). Việc kiểm tra
trên LTE Toolbox R2025a cho kết quả lần lượt là 100, 100 và 100 RB.

## 3. Kiến trúc bộ test đề xuất

Tách thành hai sản phẩm. Không dùng kết quả final test để chọn checkpoint hoặc
chỉnh hyperparameter.

### 3.1 CE-External: test cho channel estimation

Giữ schema tensor v2 để chạy trực tiếp với `best.pt`, nhưng thêm manifest và
metadata truy xuất nguồn gốc.

#### Suite CE-A: regression/IID

- Cùng tham số train, seed hoàn toàn mới và không thuộc 1-1000.
- Mục tiêu: phát hiện lỗi pipeline/checkpoint và tạo mốc so sánh với test cũ.
- 1.500 mẫu là đủ cho regression; không dùng suite này để tuyên bố khả năng
  tổng quát hóa ra ngoài simulator.

#### Suite CE-B: 3GPP canonical

Các propagation case:

- AWGN/static.
- EPA 5 Hz.
- EVA 5 Hz.
- EVA 70 Hz.
- ETU 70 Hz.
- ETU 300 Hz.

Ma trận khuyến nghị:

- SNR: `[-5, 0, 5, 10, 15, 20, 25, 30]` dB.
- Tuổi SRS: `[1, 2, 5, 10]` ms.
- 50 realization độc lập cho mỗi điểm fading; 25 cho mỗi điểm AWGN.
- Khoảng 8.800 mẫu, xấp xỉ 1,8 GB trước khi tính hiệu quả nén HDF5.

Suite này phân biệt rõ "canonical" với phép ghép chéo profile-Doppler tùy ý.

#### Suite CE-C: interpolation chưa thấy khi train

- Doppler 70 Hz cho EVA/ETU; có thể thêm 200 Hz như một stress point được nêu
  trong điều kiện uplink timing của TS 36.104 nhưng không gọi nó là core CE case.
- SNR lệch nửa bước: `[-4.5, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5]` dB.
- Tuổi SRS 6 và 7 ms; đây là các khoảng cách vẫn rơi vào UL subframe khi SRS
  bắt đầu ở subframe 2 của TDD configuration 0.
- 50 realization cho mỗi điểm.

#### Suite CE-D: implementation holdout

Sinh lại EPA/EVA/ETU từ chính bảng tap delay/path gain của TS 36.104 bằng một
engine thứ hai, ví dụ `comm.RayleighChannel` với Jakes/classical Doppler. Không
dùng seed, oscillator layout hoặc fractional-delay implementation của
`lteFadingChannel`.

Trước khi dùng làm final test phải cross-check engine thứ hai:

- Công suất tap và tổng công suất.
- RMS delay spread và maximum excess delay.
- Doppler PSD/autocorrelation.
- Không nhiễu, kênh tĩnh: LS và perfect channel phải trùng trong sai số số học.
- Cùng quy ước timing/FFT/SC-FDMA với LTE Toolbox.

Đây mới là test có giá trị cao nhất để phát hiện simulator overfitting.

### 3.2 EQ-Link: test cho channel equalizer

Không lưu chỉ pilot. Mỗi trial phải sinh transport block, UL-SCH, PUSCH data,
PUSCH DM-RS và SRS; sau đó SC-FDMA modulation, fading, AWGN, demodulation,
channel estimation, equalization và decoding.

Các nhánh phải dùng cùng received waveform:

1. Perfect CSI + MMSE: oracle upper bound.
2. `lteULChannelEstimate` + MMSE: LTE Toolbox baseline.
3. Clamped linear LS + MMSE: baseline tương ứng với code Python.
4. `best.pt` channel estimate + MMSE: hệ thống cần đánh giá.
5. Tùy chọn: perfect CSI/estimated CSI + ZF để tách ảnh hưởng equalizer.

Chạy hai chế độ noise variance:

- Oracle N0: cô lập chất lượng channel estimate.
- Estimated N0: đo receiver thực tế; mọi method phải dùng cùng một estimator N0.

FRC và modulation tối thiểu:

| FRC | Băng thông | Modulation | Mục đích |
|---|---:|---|---|
| A3-7 | 100 RB | QPSK | Robust/low-order baseline |
| A4-8 | 100 RB | 16QAM | Nhạy hơn với lỗi estimate |
| A5-7 | 100 RB | 64QAM | Stress EVM và residual channel error |

Trước hết chạy không HARQ để đo tác động thuần của estimator/equalizer. Sau đó
thêm 8 HARQ processes và throughput theo quy trình TS 36.104/36.141.

Metric phải báo cáo theo từng scenario, không chỉ một số trung bình:

- Channel NMSE mean/median/p95 và NMSE theo OFDM symbol/subcarrier.
- RMS/95th percentile EVM trên PUSCH data RE.
- Uncoded BER sau demapping.
- Coded BLER, throughput phần trăm và bit/s.
- Khoảng cách BLER/SNR so với perfect CSI và LTE Toolbox baseline.
- Latency p50/p95, peak GPU/CPU memory nếu dùng cho triển khai.

Điều kiện dừng Monte Carlo cho mỗi điểm SNR: đạt ít nhất 100 block errors hoặc
100.000 transport blocks. Báo Wilson 95% CI cho BLER và bootstrap 95% CI theo
trajectory/seed cho NMSE; không bootstrap từng RE vì các RE cùng channel realization
không độc lập.

## 4. Tính độc lập, chống leakage và khả năng tái lập

- Tạo `dev_external` và `final_external`. Có thể phân tích/tối ưu trên
  `dev_external`; chỉ mở `final_external` sau khi khóa model và threshold.
- Seed phải tách theo trajectory, không chỉ theo sample. Dùng namespace seed mới,
  ví dụ từ 100001 trở lên, và lưu toàn bộ seed trong manifest.
- Không ghép mẫu final test trở lại train. Nếu đã làm vậy, phát hành dataset
  version mới với final seeds mới.
- Manifest bắt buộc có `dataset_uuid`, `scenario_id`, nguồn/phiên bản spec,
  MATLAB version, generator git commit, channel engine, seed, TDD config, SSC,
  cell ID, FRC, profile, Doppler, SNR, tuổi SRS và checksum SHA-256 từng shard.
- Lưu raw aggregate counters cho BER/BLER (`bit_errors`, `bits`, `block_errors`,
  `blocks`), không chỉ tỷ lệ đã làm tròn.
- Generator phải fail nếu output đã tồn tại, metadata thiếu hoặc seed giao nhau.

## 5. Các giới hạn phải ghi rõ trong báo cáo

Checkpoint hiện tại không nhận mask PRB, không có chiều Rx/Tx và luôn xuất 14
symbols. Vì vậy không thể tuyên bố tổng quát cho partial allocation, bandwidth
khác 20 MHz, extended CP hay MIMO chỉ bằng cách đổi test data. Các trường hợp đó
cần thay input contract/architecture rồi train lại.

Các impairment như CFO, timing error, phase noise, IQ imbalance, ADC clipping,
PA nonlinearity và inter-cell interference nên là một `engineering stress suite`
riêng. Không gọi chúng là 3GPP conformance trừ khi từng mức impairment và tiêu
chí pass/fail được ánh xạ tới đúng điều khoản của specification.

## 6. Kế hoạch hiện thực trong repository

Các file đề xuất:

1. `generate_3gpp_ce_test.m`: tạo CE-A/B/C, schema tương thích v2 và manifest.
2. `generate_independent_ce_test.m`: CE-D bằng channel engine thứ hai.
3. `evaluate_ce_suite.py`: chạy `best.pt`, LS và xuất kết quả theo scenario cùng CI.
4. `evaluate_pusch_equalizer_suite.m`: waveform PUSCH/UL-SCH, MMSE/ZF,
   BER/BLER/EVM/throughput và perfect-CSI oracle.
5. `verify_test_manifest.py`: kiểm seed leakage, coverage, metadata và SHA-256.
6. `test_plan.yaml`: ma trận scenario được review và khóa trước khi sinh dữ liệu.

Thứ tự triển khai an toàn: CE-A/B -> CE-C -> EQ-Link không HARQ -> EQ-Link có
HARQ -> CE-D independent engine. Chỉ sau CE-D và EQ-Link mới nên kết luận về
generalization của channel estimator và hiệu quả end-to-end của equalizer.
