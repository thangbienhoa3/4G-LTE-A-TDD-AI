// Direct FP32 pointwise Conv, NCHW, stride 1, no padding, weights [Co,Ci,1,1].
// Reuse each input vector across four output channels; no packing or scratch buffer.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <immintrin.h>
#include <exception>
#include <cmath>

template<int Vectors>
static void tile(const float* x, const float* w, const float* bias, float* y,
                 int64_t ci, int64_t spatial, int64_t oc, int64_t position) {
    __m256 sums[4][Vectors];
    for (int o = 0; o < 4; ++o)
        for (int v = 0; v < Vectors; ++v) sums[o][v] = _mm256_setzero_ps();
    for (int64_t c = 0; c < ci; ++c) {
        __m256 values[Vectors];
        for (int v = 0; v < Vectors; ++v)
            values[v] = _mm256_loadu_ps(x + c * spatial + position + v * 8);
        for (int o = 0; o < 4; ++o) {
            const __m256 weight = _mm256_set1_ps(w[(oc + o) * ci + c]);
            for (int v = 0; v < Vectors; ++v)
                sums[o][v] = _mm256_fmadd_ps(values[v], weight, sums[o][v]);
        }
    }
    for (int o = 0; o < 4; ++o)
        for (int v = 0; v < Vectors; ++v)
            _mm256_storeu_ps(y + (oc + o) * spatial + position + v * 8,
                            _mm256_add_ps(sums[o][v], _mm256_set1_ps(bias[oc + o])));
}

struct PointwiseKernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x = ctx.GetInput(0), w = ctx.GetInput(1), b = ctx.GetInput(2);
            auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
            const auto ws = w.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4 || shape[0] < 1 || shape[1] < 1 || shape[2] < 1 || shape[3] < 1 ||
                ws.size() != 4 || ws[0] < 1 || ws[1] != shape[1] || ws[2] != 1 || ws[3] != 1 ||
                b.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{ws[0]})
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "PointwiseAvx2 requires NCHW and [Co,Ci,1,1] weights");
            const int64_t ci = shape[1], co = ws[0], spatial = shape[2] * shape[3];
            shape[1] = co;
            auto output = ctx.GetOutput(0, shape);
            const float* weights = w.GetTensorData<float>();
            const float* bias = b.GetTensorData<float>();
            for (int64_t n = 0; n < shape[0]; ++n) {
                const float* input = x.GetTensorData<float>() + n * ci * spatial;
                float* y = output.GetTensorMutableData<float>() + n * co * spatial;
                int64_t oc = 0;
                for (; oc + 4 <= co; oc += 4) {
                    int64_t p = 0;
                    for (; p + 16 <= spatial; p += 16) tile<2>(input, weights, bias, y, ci, spatial, oc, p);
                    for (; p + 8 <= spatial; p += 8) tile<1>(input, weights, bias, y, ci, spatial, oc, p);
                    for (; p < spatial; ++p) {
                        for (int o = 0; o < 4; ++o) {
                            float sum = 0;
                            for (int64_t c = 0; c < ci; ++c)
                                sum = std::fma(input[c * spatial + p], weights[(oc + o) * ci + c], sum);
                            y[(oc + o) * spatial + p] = sum + bias[oc + o];
                        }
                    }
                }
                // Rare channel tail keeps the operator well-defined for arbitrary Co.
                for (; oc < co; ++oc)
                    for (int64_t p = 0; p < spatial; ++p) {
                        float sum = 0;
                        for (int64_t c = 0; c < ci; ++c)
                            sum = std::fma(input[c * spatial + p], weights[oc * ci + c], sum);
                        y[oc * spatial + p] = sum + bias[oc];
                    }
            }
            return nullptr;
        } catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_FAIL, e.what()); }
        catch (...) { return Ort::GetApi().CreateStatus(ORT_FAIL, "PointwiseAvx2 failed"); }
    }
};

struct PointwiseOp : Ort::CustomOpBase<PointwiseOp, PointwiseKernel, true> {
    const char* GetName() const { return "PointwiseAvx2"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo*, void** result) const noexcept {
        try { *result = new PointwiseKernel; return nullptr; }
        catch (...) { return api.CreateStatus(ORT_FAIL, "Cannot allocate PointwiseAvx2"); }
    }
};

extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options, const OrtApiBase* base) {
    const auto* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "ORT API 20 required");
    Ort::InitApi(api);
    try {
        static PointwiseOp op;
        static Ort::CustomOpDomain domain = [&]() {
            Ort::CustomOpDomain d("local.pointwise"); d.Add(&op); return d;
        }();
        return api->AddCustomOpDomain(options, domain);
    } catch (const std::exception& e) { return api->CreateStatus(ORT_FAIL, e.what()); }
}
