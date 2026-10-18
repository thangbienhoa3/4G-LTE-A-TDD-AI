# Sinh dữ liệu MATLAB cho benchmark channel estimation LTE

Entry point: `matlab/generate_lte_benchmark_data.m`. File này dùng lại waveform,
kênh, LS/SRS, perfect target, chuẩn hóa và writer HDF5 của
`generate_siso_channel_data.m`; chế độ sinh train/val/test cũ được giữ lại.

## Chạy từ thư mục gốc dự án

```matlab
addpath('matlab');

% Đợt benchmark đầy đủ: 54.000 mẫu, khoảng 10,9 GB tensor chưa nén.
generate_lte_benchmark_data('data/lte_benchmark', ...
    SNRdB=-5:30, RealizationsPerPoint=100);

% Tiếp tục cùng cấu hình khi bị gián đoạn.
generate_lte_benchmark_data('data/lte_benchmark', Resume=true);
```

Không ghi đè shard hoàn thành. Resume đối chiếu kế hoạch, source vật lý,
metadata và tensor trước khi bỏ qua shard. Đổi cấu hình phải dùng thư mục mới.
Giới hạn 150 realization/điểm giữ nguyên namespace seed test schema-v2 hiện có.
Mặc định `SeedOffset=100000`; namespace mỗi scenario cách nhau 3000 IDs để
không giao nhau giữa 5/10/20 MHz. Với run khác cần namespace mới không giao
với dữ liệu train/val/test đã dùng; không tự suy ra toàn bộ lịch sử từ checkpoint.

## Cấu hình và ý nghĩa vật lý

- 20 MHz, 100 RB, SISO 1 TX/1 RX, normal CP, TDD config 0, SSC 0.
- Hai PUSCH DM-RS tại symbols zero-based 3 và 10; full-band, pilot-only.
- SRS được Toolbox kiểm tra lịch phát ở subframe 2. Mặc định SRS tại absolute
  subframe 12, current DM-RS tại 13: tuổi SRS 1 ms tính theo đầu subframe.
- `DelayProfile='EPA'/'EVA'/'ETU'` dùng nguyên tap delay/path power tích hợp
  trong LTE Toolbox. `DopplerFreq` là maximum Doppler Hz, không phải CFO.
- `ModelType='GMEDS'`, `NTerms=16`, `InitPhase='Random'`, seed không bằng 0,
  `NormalizePathGains='On'`, `NormalizeTxAnts='On'`, `MIMOCorrelation='Low'`.
- Sampling rate lấy từ `lteSCFDMAInfo`. Hai quan sát SRS/DM-RS giữ cùng
  channel seed, dùng `InitTime` theo absolute subframe để giữ quan hệ thời gian.
- Padding 512 samples; receiver bỏ `ChannelFilterDelay`; perfect target gọi
  `lteULPerfectChannelEstimate` với cùng offset và cấu hình kênh.
- Tap cuối ETU dài 5 us vượt normal CP ngắn nhất 144/30.72e6 s = 4.6875 us.
  Vì vậy normal-CP ETU có thể còn ISI/ICI và LS không nhiễu không nhất thiết
  bằng đáp ứng kênh diagonal từ perfect estimator. Đối chứng seed 37 tại
  20 MHz: normal-CP LS NMSE `6.4541e-5`, extended-CP diagnostic `1.7511e-31`.
  Extended CP chỉ dùng để kiểm tra nguyên nhân; dữ liệu cho checkpoint vẫn
  giữ 14 symbols normal CP. Không loại bỏ tap ETU hoặc chỉnh tap power.
- Nhiễu phức ở time domain có variance `10^(-SNRdB/10)/Nfft`; sau FFT,
  reference-RE noise variance là `10^(-SNRdB/10)`. SNR tham chiếu công suất
  kênh trung bình kỳ vọng bằng 1, không dùng công suất fading tức thời.
- Input LS, SRS và target dùng chung RMS của noisy current LS, không dùng
  target để chuẩn hóa; SRS có AWGN và nội suy comb với nearest edge extension.
- Cùng channel seed và thời điểm được dùng cho mọi SNR của một realization;
  noise substreams độc lập. Số mẫu mỗi SNR bằng nhau. Khi tính confidence
  interval, bootstrap theo seed, không coi các SNR của cùng seed là độc lập.

Ma trận mặc định ghép chéo EPA/EVA/ETU với Doppler 0/5/30/100/300 Hz.
Theo bảng MathWorks, các propagation pairs chuẩn là EPA5, EVA5, EVA70,
ETU70 và ETU300. Các tổ hợp khác là khảo sát có chủ đích; kể cả pair chuẩn
cũng chưa cấu thành conformance test TS 36.104/36.141 đầy đủ. Có thể thêm
70 Hz bằng `DopplerHz=[0 5 30 70 100 300]`; nó vẫn nằm trong miền feature
Doppler chuẩn hóa [0,300] của checkpoint.

## Dữ liệu cho Python

```text
data/lte_benchmark/
  benchmark_plan.json
  EPA_doppler_0Hz/test_bw20_part0001.h5
  EPA_doppler_5Hz/test_bw20_part0001.h5
  ...
  ETU_doppler_300Hz/test_bw20_part0001.h5
```

H5py đọc `X_input [N,7,1200,2]`, `Y_target [N,2,1200,14]`, float32,
schema-v2. Mỗi shard được shuffle đồng bộ input/target/metadata. Metadata
giữ `profile_id`, `doppler_hz`, `snr_db`, `srs_age_ms`, `seed_id`,
`sample_in_seed`, absolute subframes, RMS scale và scaled noise variance.
`benchmark_plan.json` ghi tổ hợp, seed range, file paths và completion;
đây là kế hoạch sinh, không thay thế SHA-256 dataset manifest của Python.

Python đọc bằng `SISOChannelDataset` sẵn có. Kiểm dữ liệu/manifest:

```powershell
.venv/Scripts/python.exe src/data/dataset_manifest.py build --files "data/lte_benchmark/*/test_*.h5" --output data/lte_benchmark/manifest.json
.venv/Scripts/python.exe src/data/dataset_manifest.py verify data/lte_benchmark/manifest.json
```

Dataset này phục vụ NMSE/parity/performance của estimator. Waveform chưa
có coded PUSCH payload; không dùng nó để kết luận BER/BLER.
Validator `sanity_check_siso_h5.py` hiện yêu cầu đủ cả train/val/test trong
một thư mục, nên không gọi nó trực tiếp trên benchmark chỉ có test. Dùng
kiểm tra MATLAB, `SISOChannelDataset` và dataset manifest cho bộ này.

## Nguồn chính thức

- [Propagation Channel Models](https://www.mathworks.com/help/lte/ug/propagation-channel-models.html): bảng EPA/EVA/ETU và các Doppler pairs chuẩn.
- [lteFadingChannel](https://www.mathworks.com/help/lte/ref/ltefadingchannel.html): sampling rate, GMEDS, seed, InitTime, normalization và filter delay.
- [lteULPerfectChannelEstimate](https://www.mathworks.com/help/lte/ref/lteulperfectchannelestimate.html): ground truth với timing offset.
- [ltePUSCHDRS](https://www.mathworks.com/help/lte/ref/ltepuschdrs.html), [lteSRSInfo](https://www.mathworks.com/help/lte/ref/ltesrsinfo.html): uplink references và SRS occasion.
- [PUSCH Throughput Conformance Test](https://www.mathworks.com/help/lte/ug/pusch-throughput-conformance-test.html): waveform-domain AWGN và FFT normalization.

Code sử dụng API được kiểm tra với MATLAB R2025a/LTE Toolbox 25.1; tài liệu
web hiện tại có thể hiển thị release mới hơn. Bộ test kiểm tra tap delay/power
và static noiseless parity trên EPA/EVA, đối chứng extended CP cho ETU,
deterministic channel replay,
Doppler evolution, SNR coverage, paired targets và resume không đổi shard.

