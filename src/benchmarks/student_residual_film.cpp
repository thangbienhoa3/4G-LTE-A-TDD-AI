// FP32 NCK residual/FiLM: ((a + b) * gain) + beta, no FMA/reassociation.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <immintrin.h>
#include <exception>

struct ResidualFilmKernel {
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto a=ctx.GetInput(0), b=ctx.GetInput(1), g=ctx.GetInput(2), beta=ctx.GetInput(3);
            const auto shape=a.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size()!=3 || shape[0]<1 || shape[1]<1 || shape[2]<1 ||
                b.GetTensorTypeAndShapeInfo().GetShape()!=shape ||
                g.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{shape[0],shape[1],1} ||
                beta.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{shape[0],shape[1],1})
                return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT,"Expected a/b [N,C,K], gain/beta [N,C,1]");
            auto output=ctx.GetOutput(0,shape);
            const float *pa=a.GetTensorData<float>(), *pb=b.GetTensorData<float>();
            const float *pg=g.GetTensorData<float>(), *pt=beta.GetTensorData<float>();
            float* y=output.GetTensorMutableData<float>();
            const int64_t k=shape[2];
            for (int64_t row=0; row<shape[0]*shape[1]; ++row) {
                const __m256 gain=_mm256_set1_ps(pg[row]), bias=_mm256_set1_ps(pt[row]);
                int64_t i=0, offset=row*k;
                for (; i+8<=k; i+=8) {
                    const __m256 sum=_mm256_add_ps(_mm256_loadu_ps(pa+offset+i),_mm256_loadu_ps(pb+offset+i));
                    _mm256_storeu_ps(y+offset+i,_mm256_add_ps(_mm256_mul_ps(sum,gain),bias));
                }
                for (; i<k; ++i) y[offset+i]=((pa[offset+i]+pb[offset+i])*pg[row])+pt[row];
            }
            return nullptr;
        } catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_FAIL,e.what()); }
        catch (...) { return Ort::GetApi().CreateStatus(ORT_FAIL,"ResidualFilm1D failed"); }
    }
};

struct ResidualFilmOp : Ort::CustomOpBase<ResidualFilmOp,ResidualFilmKernel,true> {
    const char* GetName() const { return "ResidualFilm1D"; }
    size_t GetInputTypeCount() const { return 4; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo*,void** result) const noexcept {
        try { *result=new ResidualFilmKernel; return nullptr; }
        catch (...) { return api.CreateStatus(ORT_FAIL,"Cannot allocate residual kernel"); }
    }
};

extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(
    OrtSessionOptions* options,const OrtApiBase* base) {
    const OrtApi* api=base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL,"ORT API20 required");
    Ort::InitApi(api);
    try {
        static ResidualFilmOp op;
        static Ort::CustomOpDomain domain=[](){ Ort::CustomOpDomain d("local.student"); d.Add(&op); return d; }();
        return api->AddCustomOpDomain(options,domain);
    } catch (const std::exception& e) { return api->CreateStatus(ORT_FAIL,e.what()); }
}
