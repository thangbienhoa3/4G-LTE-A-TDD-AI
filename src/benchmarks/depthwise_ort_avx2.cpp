// Experimental direct depthwise Conv: FP32 NCHW [N,C,K,2], weights [C,1,3,3].
// Stride 1; dilation [d,1]; symmetric padding [d,1,d,1]; bias [C].
// No packing, scratch workspace, layout conversion, or internal threading.
// DEPTHWISE_FMA builds a separate experimental op; the default remains unchanged.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <immintrin.h>
#include <exception>

struct DepthwiseKernel {
    int64_t dilation;
    explicit DepthwiseKernel(const OrtKernelInfo* info)
        : dilation(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("dilation")) {
        if (dilation < 1 || dilation > 8)
            throw Ort::Exception("dilation must be 1..8", ORT_INVALID_ARGUMENT);
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            const auto x = ctx.GetInput(0), w = ctx.GetInput(1), b = ctx.GetInput(2);
            const auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4 || shape[0] < 1 || shape[1] < 1 || shape[2] < 1 || shape[3] != 2)
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "DepthwiseW2 requires [N,C,K,2]");
            if (w.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{shape[1], 1, 3, 3} ||
                b.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{shape[1]})
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Invalid depthwise weights/bias");
            auto y = ctx.GetOutput(0, shape);
            const float* input = x.GetTensorData<float>();
            const float* weights = w.GetTensorData<float>();
            const float* bias = b.GetTensorData<float>();
            float* output = y.GetTensorMutableData<float>();
            const int64_t channels = shape[1], height = shape[2];
            const __m256 left_mask = _mm256_castsi256_ps(_mm256_setr_epi32(0,-1,0,-1,0,-1,0,-1));
            const __m256 right_mask = _mm256_castsi256_ps(_mm256_setr_epi32(-1,0,-1,0,-1,0,-1,0));
            for (int64_t nc = 0; nc < shape[0] * channels; ++nc) {
                const float* plane = input + nc * height * 2;
                float* result = output + nc * height * 2;
                const float* kernel = weights + (nc % channels) * 9;
                const float cb = bias[nc % channels];
                auto scalar_row = [&](int64_t row) {
                    for (int col = 0; col < 2; ++col) {
                        float sum = 0;
                        for (int ky = 0; ky < 3; ++ky) {
                            const int64_t sy = row + (ky - 1) * dilation;
                            if (sy < 0 || sy >= height) continue;
                            for (int kx = 0; kx < 3; ++kx) {
                                const int sx = col + kx - 1;
                                if (sx >= 0 && sx < 2) sum += plane[sy * 2 + sx] * kernel[ky * 3 + kx];
                            }
                        }
                        result[row * 2 + col] = sum + cb;
                    }
                };
                int64_t row = 0;
                for (; row < height && row < dilation; ++row) scalar_row(row);
                for (; row + 4 <= height - dilation; row += 4) {
#ifdef DEPTHWISE_FMA
                    // Independent accumulators shorten the serial dependency chain.
                    __m256 sum_left = _mm256_setzero_ps();
                    __m256 sum_center = _mm256_setzero_ps();
                    __m256 sum_right = _mm256_setzero_ps();
#else
                    __m256 sum = _mm256_setzero_ps();
#endif
                    for (int ky = 0; ky < 3; ++ky) {
                        const __m256 center = _mm256_loadu_ps(plane + (row + (ky - 1) * dilation) * 2);
                        // Swap the two columns within each row, then mask padded columns.
                        const __m256 swapped = _mm256_permute_ps(center, 0xB1);
                        const __m256 left = _mm256_and_ps(swapped, left_mask);
                        const __m256 right = _mm256_and_ps(swapped, right_mask);
#ifdef DEPTHWISE_FMA
                        sum_left = _mm256_fmadd_ps(left, _mm256_set1_ps(kernel[ky * 3]), sum_left);
                        sum_center = _mm256_fmadd_ps(center, _mm256_set1_ps(kernel[ky * 3 + 1]), sum_center);
                        sum_right = _mm256_fmadd_ps(right, _mm256_set1_ps(kernel[ky * 3 + 2]), sum_right);
#else
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(left, _mm256_set1_ps(kernel[ky * 3])));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(center, _mm256_set1_ps(kernel[ky * 3 + 1])));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(right, _mm256_set1_ps(kernel[ky * 3 + 2])));
#endif
                    }
#ifdef DEPTHWISE_FMA
                    const __m256 sum = _mm256_add_ps(_mm256_add_ps(sum_left, sum_center), sum_right);
#endif
                    _mm256_storeu_ps(result + row * 2, _mm256_add_ps(sum, _mm256_set1_ps(cb)));
                }
                for (; row < height; ++row) scalar_row(row);
            }
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "DepthwiseW2 failed");
        }
    }
};

struct DepthwiseOp : Ort::CustomOpBase<DepthwiseOp, DepthwiseKernel, true> {
    const char* GetName() const {
#ifdef DEPTHWISE_FMA
        return "DepthwiseW2Fma";
#else
        return "DepthwiseW2";
#endif
    }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** kernel) const noexcept {
        try { *kernel = new DepthwiseKernel(info); return nullptr; }
        catch (const std::exception& e) { return api.CreateStatus(ORT_FAIL, e.what()); }
    }
};

extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* base) {
    const auto* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "ORT API 20 required");
    Ort::InitApi(api);
    try {
        static DepthwiseOp op;
        static Ort::CustomOpDomain domain = [&]() {
#ifdef DEPTHWISE_FMA
            Ort::CustomOpDomain result("local.depthwise.fma");
#else
            Ort::CustomOpDomain result("local.depthwise");
#endif
            result.Add(&op); return result;
        }();
        return api->AddCustomOpDomain(options, domain);
    } catch (const std::exception& e) { return api->CreateStatus(ORT_FAIL, e.what()); }
}
