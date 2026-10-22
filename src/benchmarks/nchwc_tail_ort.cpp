// Keep ORT's native NCHWc Conv and packed weights. Fuse its four-node epilogue.
// Input 0 has logical [N,C,H,W], physical [N,C/8,H*W,8] (ORT NCHWc block 8).
// Residual/output are NCHW; gain/bias are [N,C,1,1]. FP32, no FMA/fast-math.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <immintrin.h>
#include <exception>

// Transpose eight spatial rows x eight adjacent channels into NCHW vectors.
static void transpose8(__m256* r) {
    __m256 a[8], b[8];
    for (int i = 0; i < 8; i += 2) {
        a[i] = _mm256_unpacklo_ps(r[i], r[i+1]);
        a[i+1] = _mm256_unpackhi_ps(r[i], r[i+1]);
    }
    b[0] = _mm256_shuffle_ps(a[0], a[2], 0x44);
    b[1] = _mm256_shuffle_ps(a[0], a[2], 0xEE);
    b[2] = _mm256_shuffle_ps(a[1], a[3], 0x44);
    b[3] = _mm256_shuffle_ps(a[1], a[3], 0xEE);
    b[4] = _mm256_shuffle_ps(a[4], a[6], 0x44);
    b[5] = _mm256_shuffle_ps(a[4], a[6], 0xEE);
    b[6] = _mm256_shuffle_ps(a[5], a[7], 0x44);
    b[7] = _mm256_shuffle_ps(a[5], a[7], 0xEE);
    for (int i = 0; i < 4; ++i) {
        r[i] = _mm256_permute2f128_ps(b[i], b[i+4], 0x20);
        r[i+4] = _mm256_permute2f128_ps(b[i], b[i+4], 0x31);
    }
}

struct TailKernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x = ctx.GetInput(0), residual = ctx.GetInput(1);
            auto gain = ctx.GetInput(2), bias = ctx.GetInput(3);
            const auto s = x.GetTensorTypeAndShapeInfo().GetShape();
            if (s.size() != 4 || s[0] < 1 || s[1] < 8 || s[1] % 8 || s[2] < 1 || s[3] < 1 ||
                residual.GetTensorTypeAndShapeInfo().GetShape() != s ||
                gain.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{s[0],s[1],1,1} ||
                bias.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{s[0],s[1],1,1})
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "BlockedTail8 requires matched block-8 tensors");
            auto output = ctx.GetOutput(0, s);
            const float* packed = x.GetTensorData<float>();
            const float* skip = residual.GetTensorData<float>();
            const float* g = gain.GetTensorData<float>();
            const float* beta = bias.GetTensorData<float>();
            float* y = output.GetTensorMutableData<float>();
            const int64_t channels = s[1], spatial = s[2] * s[3];
            for (int64_t n = 0; n < s[0]; ++n)
                for (int64_t cb = 0; cb < channels; cb += 8) {
                    const float* block = packed + n * channels * spatial + cb * spatial;
                    int64_t p = 0;
                    for (; p + 8 <= spatial; p += 8) {
                        __m256 values[8];
                        for (int c = 0; c < 8; ++c) values[c] = _mm256_loadu_ps(block + p * 8 + c * 8);
                        transpose8(values);
                        for (int c = 0; c < 8; ++c) {
                            const int64_t nc = n * channels + cb + c;
                            const int64_t offset = nc * spatial + p;
                            const __m256 sum = _mm256_add_ps(values[c], _mm256_loadu_ps(skip + offset));
                            const __m256 scaled = _mm256_mul_ps(sum, _mm256_set1_ps(g[nc]));
                            _mm256_storeu_ps(y + offset, _mm256_add_ps(scaled, _mm256_set1_ps(beta[nc])));
                        }
                    }
                    for (; p < spatial; ++p)
                        for (int c = 0; c < 8; ++c) {
                            const int64_t nc = n * channels + cb + c;
                            y[nc * spatial + p] = (block[p * 8 + c] + skip[nc * spatial + p]) * g[nc] + beta[nc];
                        }
                }
            return nullptr;
        } catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_FAIL, e.what()); }
        catch (...) { return Ort::GetApi().CreateStatus(ORT_FAIL, "BlockedTail8 failed"); }
    }
};

struct TailOp : Ort::CustomOpBase<TailOp, TailKernel, true> {
    const char* GetName() const { return "BlockedTail8"; }
    size_t GetInputTypeCount() const { return 4; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo*, void** result) const noexcept {
        try { *result = new TailKernel; return nullptr; }
        catch (...) { return api.CreateStatus(ORT_FAIL, "Cannot allocate BlockedTail8"); }
    }
};

extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* base) {
    const auto* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "ORT API 20 required");
    Ort::InitApi(api);
    try {
        static TailOp op;
        static Ort::CustomOpDomain domain = [&]() {
            Ort::CustomOpDomain d("local.nchwc_tail"); d.Add(&op); return d;
        }();
        return api->AddCustomOpDomain(options, domain);
    } catch (const std::exception& e) { return api->CreateStatus(ORT_FAIL, e.what()); }
}
