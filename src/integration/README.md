# Tích hợp AI channel estimator vào FlexRAN

Đọc flexran_structs_reference.md trước mọi task tích hợp. Đây là khung định hướng,
chưa phải thư viện inference ONNX chạy trực tiếp trong FlexRAN.

## Hợp đồng đã đối chiếu
Model: artifacts/models/best_student.onnx, đường dẫn từ repository root.
SHA-256: b4bc04d25646f8d863dc253e5b15d152efd8388bb5ce833435d4814991c37127.
Nguồn: configs/pusch_student_contract.json, src/deployment/pusch_onnx_runtime.py,
matlab/benchmark_pusch_rb.m, src/estimation/subband.py.

Input tên input: float32 C-order [1,7,K,2], K=12*RB.
Feature: LS real, LS imag, SRS real, SRS imag, SNR, Doppler, SRS age.
DMRS zero-based symbol 3 và 10, normal CP 14 symbol.
Output tên output: hợp đồng [1,2,K,14] (real/imag); metadata có hai chiều output
symbolic, backend phải kiểm tra shape thực tế khi chạy.

RMS=max(sqrt(mean(|LS|^2)),1e-8) trên hai pilot và toàn allocation.
LS/SRS chia cùng RMS. SNR=(dB+5)/35, Doppler=Hz/300, age=(ms-1)/9.
SRS [K,I/Q] lặp lại cho hai pilot theo baseline MATLAB.
Không clip ngầm; ngoài [-5,30] dB, [0,300] Hz, [1,10] ms trả lỗi.
Output nhân RMS trước commit. Không normalize thêm trong backend.

## Luồng tích hợp
1. FlexRAN tạo DMRS, LS, SRS và channel estimate truyền thống.
2. Adapter prepare kiểm tra cấu hình, pack LS/SRS vật lý và context vào ai_feature_input.
3. ai_estimate pack feature, gọi engine, kiểm tra NaN/Inf và hoàn nguyên RMS.
4. Adapter commit kiểm tra pointer/stride/capacity trước mọi ghi rồi chuyển [2,K,14]
   sang layout equalizer. Chỉ sửa DATA_PARAMS với mapping đã xác nhận.
5. Nếu status khác AI_OK, dùng kết quả truyền thống đã có.

Không cập nhật noise, SINR, TA, CFO, IRC từ output model khi chưa có thuật toán phù hợp.

## Các file
- feature_builder.h/.c: chuẩn hóa và đóng gói, độc lập SDK.
- channel_estimator.h/.c: điều phối, staging, kiểm tra, adapter FlexRAN.
- onnx_engine.h/.cpp: callback ABI C, mặc định disabled.
- subband.h/.cpp: kiểm tra RB, full allocation; chưa triển khai crop/blend.
- config/inference.json: manifest tham chiếu, chưa có JSON loader C.
- models/: để trống, không nhân bản model từ artifacts.

## Phần host còn phải triển khai
Bind ai_onnx_engine.run với ONNX Runtime C/C++ tại khởi tạo worker. Kiểm tra hash,
tên/type/shape, chọn provider/thread theo benchmark và warm up.
Callback phải điền toàn bộ output đúng shape và chuyển exception thành status.
Session và workspace tạo một lần, mỗi worker có workspace riêng, buffer không alias.
Host phải đọc manifest trước khi bật AI. Chưa bind engine thì trả AI_UNAVAILABLE.

Bật AI_WITH_FLEXRAN khi có ba header SDK và macro build thật. Cài prepare/commit
dựa trên layout buffer và caller equalizer đã kiểm chứng. Không viết lại typedef.
Adapter phải từ chối CP/MIMO/hopping/Cat-M chưa hỗ trợ.
Full allocation khác crop 300/overlap 48 do GroupNorm; đổi mode cần kiểm chứng lại.

## Kiểm thử
Test C++ dùng backend giả kiểm tra feature/RMS, hoàn nguyên và bảo toàn output
khi capacity/context/inference lỗi. Không chứng minh runtime ONNX hoặc ABI FlexRAN.
Chưa có SDK FlexRAN/ONNX Runtime C++ nên chưa kiểm thử end-to-end.
Trước chạy thật cần so sánh tensor/output với Python bridge, đánh giá EVM/BER/BLER,
đo latency p95/p99 trên PUSCH và allocation thực.
