// Experimental CPU custom op: FP32 x[N,C,K,P] * gain[N,C,1,1] + bias[N,C,1,1].
// Gain already includes (1 + scale), as computed by the original ONNX graph.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <immintrin.h>
#include <exception>

struct AffineKernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext context(raw);
            auto x = context.GetInput(0);
            auto gain = context.GetInput(1);
            auto bias = context.GetInput(2);
            const auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0)
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "AffineAvx2 requires positive rank-four x");
            const std::vector<int64_t> expected{shape[0], shape[1], 1, 1};
            if (gain.GetTensorTypeAndShapeInfo().GetShape() != expected ||
                bias.GetTensorTypeAndShapeInfo().GetShape() != expected)
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "AffineAvx2 gain/bias must be [N,C,1,1]");
            auto y = context.GetOutput(0, shape);
            const float* input = x.GetTensorData<float>();
            const float* gains = gain.GetTensorData<float>();
            const float* biases = bias.GetTensorData<float>();
            float* output = y.GetTensorMutableData<float>();
            const int64_t width = shape[2] * shape[3];
            for (int64_t row = 0; row < shape[0] * shape[1]; ++row) {
                const __m256 vg = _mm256_set1_ps(gains[row]);
                const __m256 vb = _mm256_set1_ps(biases[row]);
                const int64_t offset = row * width;
                int64_t i = 0;
                for (; i + 8 <= width; i += 8) {
                    const __m256 vx = _mm256_loadu_ps(input + offset + i);
                    _mm256_storeu_ps(output + offset + i,
                                    _mm256_add_ps(_mm256_mul_ps(vx, vg), vb));
                }
                for (; i < width; ++i)
                    output[offset + i] = input[offset + i] * gains[row] + biases[row];
            }
            return nullptr;
        } catch (const std::exception& error) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, error.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "AffineAvx2 failed");
        }
    }
};

struct AffineOp : Ort::CustomOpBase<AffineOp, AffineKernel, true> {
    const char* GetName() const { return "AffineAvx2"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo*, void** kernel) const noexcept {
        try { *kernel = new AffineKernel; return nullptr; }
        catch (...) { return api.CreateStatus(ORT_FAIL, "Cannot allocate AffineAvx2 kernel"); }
    }
};

// The domain and descriptor must outlive all sessions using this DLL.
extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* base) {
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "ORT API 20 required");
    Ort::InitApi(api);
    try {
        static AffineOp op;
        static Ort::CustomOpDomain domain = [&]() {
            Ort::CustomOpDomain result("local.avx2");
            result.Add(&op);
            return result;
        }();
        return api->AddCustomOpDomain(options, domain);
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}
