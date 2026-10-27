// Static flat-32x4 CPU fusions. NCK FP32; B=Rx=1, K=300 only.
// Retain ORT Log/ReduceMean/Conv kernels where their rounding is significant.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <immintrin.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#pragma fp_contract(off)

// This entry point contains no AVX instructions and is safe before registration.
extern "C" __declspec(dllexport) int StudentFastSupported() {
    int registers[4];__cpuid(registers,1);
    const int required=(1<<12)|(1<<27)|(1<<28); // FMA, OSXSAVE, AVX.
    if((registers[2]&required)!=required || (_xgetbv(0)&6)!=6) return 0;
    __cpuidex(registers,7,0);return (registers[1]&(1<<5))!=0;
}
extern "C" __declspec(dllexport) int StudentFastCpuSignature() {
    int registers[4];__cpuid(registers,1);return registers[0];
}

namespace {
constexpr int K = 300, C = 32;
Ort::MemoryInfo memory = Ort::MemoryInfo(nullptr);
Ort::Value tensor(float* p, size_t count, std::initializer_list<int64_t> shape) {
    return Ort::Value::CreateTensor<float>(memory, p, count, shape.begin(), shape.size());
}
void check(Ort::ConstValue value, std::initializer_list<int64_t> shape) {
    if (value.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>(shape))
        throw std::invalid_argument("Student fast operator shape mismatch");
}
Ort::Op make_op(const OrtKernelInfo* info, const char* name,
                const std::vector<Ort::OpAttr>& attrs, int inputs=1, const char* domain="", int version=11) {
    const char* types[] = {"T"};
    ONNXTensorElementDataType values[] = {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    return Ort::Op::Create(info, name, domain, version, types, values, 1,
                           attrs.data(), attrs.size(), inputs, 1);
}
void invoke(Ort::Op& op, const OrtKernelContext* context,
            std::initializer_list<const OrtValue*> inputs, OrtValue* output) {
    op.Invoke(context, inputs.begin(), inputs.size(), &output, 1);
}

struct Features {
    Ort::Op log, mean_dmrs, mean_mask;
    explicit Features(const OrtKernelInfo* info) : log(make_op(info,"Log",{})),
        mean_dmrs(nullptr), mean_mask(nullptr) {
        const int64_t axes_dmrs[]={2,3}, axes_mask[]={1}, no=0, yes=1;
        std::vector<Ort::OpAttr> a;
        a.emplace_back("axes",axes_dmrs,2,ORT_OP_ATTR_INTS);
        a.emplace_back("keepdims",&no,1,ORT_OP_ATTR_INT);
        mean_dmrs=make_op(info,"ReduceMean",a);
        a.clear(); a.emplace_back("axes",axes_mask,1,ORT_OP_ATTR_INTS);
        a.emplace_back("keepdims",&yes,1,ORT_OP_ATTR_INT);
        mean_mask=make_op(info,"ReduceMean",a);
    }
    void compute(const float* dp,const float* sp,float fd,float* f,float* context,OrtKernelContext* raw) {
        alignas(32) float before[4*K], logs[2*K], after[2*K];
        std::memcpy(f,dp,4*K*sizeof(float));
        for(int i=0;i<4*K;++i) before[i]=1.f+dp[4*K+i];
        auto in=tensor(before,4*K,{1,2,2,K});
        auto out=tensor(f+4*K,4*K,{1,2,2,K});
        invoke(log,raw,{in},out);
        auto reduction=tensor(context,2,{1,2});
        invoke(mean_dmrs,raw,{out},reduction);
        for(int i=0;i<2*K;++i) logs[i]=1.f+std::max(sp[3*K+i],0.f);
        auto sin=tensor(logs,2*K,{1,2,K}); auto sout=tensor(after,2*K,{1,2,K});
        invoke(log,raw,{sin},sout);
        for(int i=0;i<K;++i) {
            const float mask=sp[2*K+i];
            f[8*K+i]=sp[i]*mask; f[9*K+i]=sp[K+i]*mask; f[10*K+i]=mask;
            f[11*K+i]=after[i]*mask; f[12*K+i]=after[K+i]*mask;
        }
        auto mask=tensor(f+10*K,K,{1,K}); auto coverage=tensor(context+3,1,{1,1});
        invoke(mean_mask,raw,{mask},coverage);
        context[2]=fd/300.f;
        std::fill(f+13*K,f+14*K,context[2]);
    }
    void run(Ort::KernelContext& ctx, OrtKernelContext* raw) {
        auto d=ctx.GetInput(0), s=ctx.GetInput(1), fd=ctx.GetInput(2);
        check(d,{1,1,4,2,K}); check(s,{1,1,5,K}); check(fd,{1,1});
        auto fv=ctx.GetOutput(0,{1,14,K}), cv=ctx.GetOutput(1,{1,4});
        compute(d.GetTensorData<float>(),s.GetTensorData<float>(),fd.GetTensorData<float>()[0],
                fv.GetTensorMutableData<float>(),cv.GetTensorMutableData<float>(),raw);
    }
};

void film(float* y, const float* residual, const float* projected, const float* params) {
    for(int c=0;c<C;++c) {
        const float gain=params[c]+1.f, beta=params[C+c];
        const __m256 g=_mm256_set1_ps(gain), b=_mm256_set1_ps(beta);
        int k=0; const int offset=c*K;
        for(;k+8<=K;k+=8) {
            __m256 x=_mm256_add_ps(_mm256_loadu_ps(residual+offset+k),_mm256_loadu_ps(projected+offset+k));
            _mm256_storeu_ps(y+offset+k,_mm256_add_ps(_mm256_mul_ps(x,g),b));
        }
        for(;k<K;++k) y[offset+k]=((residual[offset+k]+projected[offset+k])*gain)+beta;
    }
}
struct Film {
    int64_t block;
    explicit Film(const OrtKernelInfo* info):block(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("block")) {
        if(block<0||block>=4) throw std::invalid_argument("Invalid student block");
    }
    void run(Ort::KernelContext& ctx, OrtKernelContext*) {
        auto a=ctx.GetInput(0), b=ctx.GetInput(1), p=ctx.GetInput(2);
        const auto shape=a.GetTensorTypeAndShapeInfo().GetShape();
        if(shape!=std::vector<int64_t>{1,C,K}&&shape!=std::vector<int64_t>{1,C,1,K})
            throw std::invalid_argument("Expected static student features");
        if(b.GetTensorTypeAndShapeInfo().GetShape()!=shape) throw std::invalid_argument("Residual shape mismatch");
        check(p,{1,256});
        auto y=ctx.GetOutput(0,shape);
        film(y.GetTensorMutableData<float>(),a.GetTensorData<float>(),b.GetTensorData<float>(),p.GetTensorData<float>()+block*2*C);
    }
};
struct Project : Film {
    Ort::Op conv;
    explicit Project(const OrtKernelInfo* info):Film(info),conv(make_op(info,"Conv",{},3)) {}
    void run(Ort::KernelContext& ctx, OrtKernelContext* raw) {
        auto x=ctx.GetInput(0), w=ctx.GetInput(1), b=ctx.GetInput(2), a=ctx.GetInput(3), p=ctx.GetInput(4);
        check(x,{1,64,K}); check(w,{C,64,1}); check(b,{C}); check(a,{1,C,K}); check(p,{1,256});
        alignas(32) float projected[C*K];
        auto temp=tensor(projected,C*K,{1,C,K});
        invoke(conv,raw,{x,w,b},temp);
        auto y=ctx.GetOutput(0,{1,C,K});
        film(y.GetTensorMutableData<float>(),a.GetTensorData<float>(),projected,p.GetTensorData<float>()+block*2*C);
    }
};
struct Output {
    explicit Output(const OrtKernelInfo*) {}
    static void compute(const float* hp,const float* dp,const float* ap,const float* ip,float* y) {
        const __m256i indices=_mm256_set_epi32(7*K,6*K,5*K,4*K,3*K,2*K,K,0);
        const __m128i indices4=_mm_set_epi32(3*K,2*K,K,0);
        const __m256 alpha=_mm256_loadu_ps(ap),inv=_mm256_loadu_ps(ip);
        const __m128 alpha4=_mm_loadu_ps(ap+8),inv4=_mm_loadu_ps(ip+8);
        for(int c=0;c<2;++c) for(int k=0;k<K;++k) {
            const float first=dp[c*2*K+k],second=dp[c*2*K+K+k];
            float* dest=y+(c*K+k)*14;const float* head=hp+c*14*K+k;
            __m256 base=_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(first),inv),_mm256_mul_ps(_mm256_set1_ps(second),alpha));
            _mm256_storeu_ps(dest,_mm256_add_ps(base,_mm256_i32gather_ps(head,indices,4)));
            __m128 base4=_mm_add_ps(_mm_mul_ps(_mm_set1_ps(first),inv4),_mm_mul_ps(_mm_set1_ps(second),alpha4));
            _mm_storeu_ps(dest+8,_mm_add_ps(base4,_mm_i32gather_ps(head+8*K,indices4,4)));
            for(int t=12;t<14;++t) dest[t]=(first*ip[t]+second*ap[t])+head[t*K];
        }
    }
    void run(Ort::KernelContext& ctx, OrtKernelContext*) {
        auto h=ctx.GetInput(0), d=ctx.GetInput(1), alpha=ctx.GetInput(2), inv=ctx.GetInput(3);
        const auto shape=h.GetTensorTypeAndShapeInfo().GetShape();
        if(shape!=std::vector<int64_t>{1,28,K}&&shape!=std::vector<int64_t>{1,28,1,K})
            throw std::invalid_argument("Expected static student head");
        check(d,{1,1,4,2,K}); check(alpha,{1,1,1,14}); check(inv,{1,1,1,14});
        const float *hp=h.GetTensorData<float>(), *dp=d.GetTensorData<float>();
        const float *ap=alpha.GetTensorData<float>(), *ip=inv.GetTensorData<float>();
        auto out=ctx.GetOutput(0,{1,1,2,K,14}); float* y=out.GetTensorMutableData<float>();
        compute(hp,dp,ap,ip,y);
    }
};
struct Depthwise {
    int64_t dilation;
    explicit Depthwise(const OrtKernelInfo* info):dilation(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("dilation")) {
        if(dilation!=1&&dilation!=2&&dilation!=4&&dilation!=8) throw std::invalid_argument("Invalid dilation");
    }
    static void compute(const float* xp,const float* wp,const float* bp,float* y,int dilation) {
        for(int c=0;c<C;++c) {
          int k=0;
          for(;k<int(dilation);++k) {
            float sum=0.f;
            for(int j=0;j<3;++j) { int pos=k+(j-1)*int(dilation);
                sum += (pos>=0&&pos<K ? xp[c*K+pos]:0.f)*wp[c*3+j]; }
            y[c*K+k]=std::max(sum+bp[c],0.f);
          }
          const __m256 w0=_mm256_set1_ps(wp[c*3]),w1=_mm256_set1_ps(wp[c*3+1]),w2=_mm256_set1_ps(wp[c*3+2]);
          const __m256 bias=_mm256_set1_ps(bp[c]),zero=_mm256_setzero_ps();
          for(;k+8+int(dilation)<=K;k+=8) {
            __m256 sum=_mm256_add_ps(zero,_mm256_mul_ps(_mm256_loadu_ps(xp+c*K+k-dilation),w0));
            sum=_mm256_add_ps(sum,_mm256_mul_ps(_mm256_loadu_ps(xp+c*K+k),w1));
            sum=_mm256_add_ps(sum,_mm256_mul_ps(_mm256_loadu_ps(xp+c*K+k+dilation),w2));
            _mm256_storeu_ps(y+c*K+k,_mm256_max_ps(_mm256_add_ps(sum,bias),zero));
          }
          for(;k<K;++k) {
            float sum=0.f;
            for(int j=0;j<3;++j) { int pos=k+(j-1)*int(dilation);
                sum += (pos>=0&&pos<K ? xp[c*K+pos]:0.f)*wp[c*3+j]; }
            y[c*K+k]=std::max(sum+bp[c],0.f);
          }
        }
    }
    void run(Ort::KernelContext& ctx, OrtKernelContext*) {
        auto x=ctx.GetInput(0), w=ctx.GetInput(1), b=ctx.GetInput(2);
        check(x,{1,C,K}); check(w,{C,1,3}); check(b,{C});
        auto out=ctx.GetOutput(0,{1,C,K});
        compute(x.GetTensorData<float>(),w.GetTensorData<float>(),b.GetTensorData<float>(),out.GetTensorMutableData<float>(),int(dilation));
    }
};

// Immutable constants are validated/copied once; invocation-local scratch makes
// the executor reentrant. ORT owns the pointwise algorithms and their rounding.
struct Backbone {
    Ort::Op conv,expand;
    bool use_gemm;
    std::vector<Ort::Value> constants;
    Backbone(const OrtKernelInfo* info,int alpha_index):conv(nullptr),expand(nullptr),
        use_gemm(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("gemm")!=0) {
        std::vector<Ort::OpAttr> attrs;const char activation[]="Relu";
        if(use_gemm) {
            const int64_t no=0;const float one=1.f;
            attrs.emplace_back("transA",&no,1,ORT_OP_ATTR_INT);attrs.emplace_back("transB",&no,1,ORT_OP_ATTR_INT);
            attrs.emplace_back("alpha",&one,1,ORT_OP_ATTR_FLOAT);attrs.emplace_back("beta",&one,1,ORT_OP_ATTR_FLOAT);
        }
        conv=make_op(info,use_gemm?"Gemm":"Conv",attrs,3);
        attrs.emplace_back("activation",activation,4,ORT_OP_ATTR_STRING);
        expand=make_op(info,use_gemm?"FusedGemm":"FusedConv",attrs,3,"com.microsoft",1);
        std::vector<std::vector<int64_t>> shapes={{C,14,1},{C}};
        for(int block=0;block<4;++block)
            shapes.insert(shapes.end(),{{C,1,3},{C},{64,C,1},{64},{C,64,1},{C}});
        shapes.insert(shapes.end(),{{28,C,1},{28},{1,1,1,14},{1,1,1,14}});
        Ort::AllocatorWithDefaultOptions allocator;constants.reserve(shapes.size());
        for(size_t i=0;i<shapes.size();++i) {
            int is_constant=0;const size_t index=i<28?i+3:alpha_index+i-28;
            auto value=Ort::ConstKernelInfo(info).GetTensorConstantInput(index,&is_constant);
            if(!is_constant||value.GetTensorTypeAndShapeInfo().GetShape()!=shapes[i])
                throw std::invalid_argument("Student backbone requires fixed trained initializer shapes");
            auto allocated_shape=shapes[i];
            if(use_gemm && i<28 && !(i>=2 && i<26 && (i-2)%6<2)) {
                if(allocated_shape.size()==3) allocated_shape.pop_back();
                else allocated_shape.push_back(1);
            }
            constants.push_back(Ort::Value::CreateTensor<float>(allocator,allocated_shape.data(),allocated_shape.size()));
            const size_t count=value.GetTensorTypeAndShapeInfo().GetElementCount();
            std::memcpy(constants.back().GetTensorMutableData<float>(),value.GetTensorData<float>(),count*sizeof(float));
        }
    }
    void compute(Ort::ConstValue f,const float* params,const float* dmrs,float* output,OrtKernelContext* raw) {
        alignas(32) float hidden[C*K],projected[C*K],dw[C*K],expanded[64*K],head[28*K];
        auto hv=use_gemm?tensor(hidden,C*K,{C,K}):tensor(hidden,C*K,{1,C,K});
        auto dv=use_gemm?tensor(dw,C*K,{C,K}):tensor(dw,C*K,{1,C,K});
        auto ev=use_gemm?tensor(expanded,64*K,{64,K}):tensor(expanded,64*K,{1,64,K});
        auto pv=use_gemm?tensor(projected,C*K,{C,K}):tensor(projected,C*K,{1,C,K});
        auto headv=use_gemm?tensor(head,28*K,{28,K}):tensor(head,28*K,{1,28,K});
        auto fv=tensor(const_cast<float*>(f.GetTensorData<float>()),14*K,{14,K});
        if(use_gemm) invoke(conv,raw,{constants[0],fv,constants[1]},hv);
        else invoke(conv,raw,{f,constants[0],constants[1]},hv);
        for(int block=0;block<4;++block) {
            int offset=2+block*6;
            Depthwise::compute(hidden,constants[offset].GetTensorData<float>(),constants[offset+1].GetTensorData<float>(),dw,1<<block);
            if(use_gemm) {
                invoke(expand,raw,{constants[offset+2],dv,constants[offset+3]},ev);
                invoke(conv,raw,{constants[offset+4],ev,constants[offset+5]},pv);
            } else {
                invoke(expand,raw,{dv,constants[offset+2],constants[offset+3]},ev);
                invoke(conv,raw,{ev,constants[offset+4],constants[offset+5]},pv);
            }
            film(hidden,hidden,projected,params+block*2*C);
        }
        if(use_gemm) invoke(conv,raw,{constants[26],hv,constants[27]},headv);
        else invoke(conv,raw,{hv,constants[26],constants[27]},headv);
        Output::compute(head,dmrs,constants[28].GetTensorData<float>(),constants[29].GetTensorData<float>(),output);
    }
};
struct Core : Backbone {
    explicit Core(const OrtKernelInfo* info):Backbone(info,31) {}
    void run(Ort::KernelContext& ctx, OrtKernelContext* raw) {
        auto f=ctx.GetInput(0),params=ctx.GetInput(1),d=ctx.GetInput(2);
        check(f,{1,14,K});check(params,{1,256});check(d,{1,1,4,2,K});
        auto y=ctx.GetOutput(0,{1,1,2,K,14});
        compute(f,params.GetTensorData<float>(),d.GetTensorData<float>(),y.GetTensorMutableData<float>(),raw);
    }
};
struct Executor : Backbone {
    Features features;
    alignas(32) float weights[4][256],bias[256];
    explicit Executor(const OrtKernelInfo* info):Backbone(info,33),features(info) {
        int yes=0;auto w=Ort::ConstKernelInfo(info).GetTensorConstantInput(31,&yes);
        if(!yes) throw std::invalid_argument("FiLM weights must be constant");check(w,{256,4});
        auto b=Ort::ConstKernelInfo(info).GetTensorConstantInput(32,&yes);
        if(!yes) throw std::invalid_argument("FiLM bias must be constant");check(b,{256});
        for(int o=0;o<256;++o) for(int i=0;i<4;++i) weights[i][o]=w.GetTensorData<float>()[o*4+i];
        std::memcpy(bias,b.GetTensorData<float>(),sizeof(bias));
    }
    void run(Ort::KernelContext& ctx, OrtKernelContext* raw) {
        auto d=ctx.GetInput(0),s=ctx.GetInput(1),fd=ctx.GetInput(2);
        check(d,{1,1,4,2,K});check(s,{1,1,5,K});check(fd,{1,1});
        alignas(32) float f[14*K],context[4],params[256];
        features.compute(d.GetTensorData<float>(),s.GetTensorData<float>(),fd.GetTensorData<float>()[0],f,context,raw);
        // Match the installed MLAS packed Gemm: channel-order FMA, then bias.
        // Residual/FiLM itself continues to use separate multiply and add.
        for(int o=0;o<256;o+=8) {
            __m256 v=_mm256_mul_ps(_mm256_load_ps(weights[0]+o),_mm256_set1_ps(context[0]));
            for(int i=1;i<4;++i) v=_mm256_fmadd_ps(_mm256_load_ps(weights[i]+o),_mm256_set1_ps(context[i]),v);
            _mm256_store_ps(params+o,_mm256_add_ps(v,_mm256_load_ps(bias+o)));
        }
        auto fv=tensor(f,14*K,{1,14,K});auto y=ctx.GetOutput(0,{1,1,2,K,14});
        compute(fv.GetConst(),params,d.GetTensorData<float>(),y.GetTensorMutableData<float>(),raw);
    }
};

// Vectorize across frequency, retaining channel accumulation order and a
// separate bias addition. Explicit FMA matches the MLAS channel-order dot product.
void pointwise(const float* x,const float* w,const float* b,float* y,int cin,int cout,bool relu) {
    for(int oc=0;oc<cout;oc+=2) {
        if(oc+1>=cout) throw std::invalid_argument("Expected even output channels");
        int k=0;
        for(;k+32<=K;k+=32) {
            __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;
            __m256 b0=a0,b1=a0,b2=a0,b3=a0;
            for(int ic=0;ic<cin;++ic) {
                const __m256 w0=_mm256_set1_ps(w[oc*cin+ic]),w1=_mm256_set1_ps(w[(oc+1)*cin+ic]);
                const __m256 x0=_mm256_loadu_ps(x+ic*K+k),x1=_mm256_loadu_ps(x+ic*K+k+8);
                const __m256 x2=_mm256_loadu_ps(x+ic*K+k+16),x3=_mm256_loadu_ps(x+ic*K+k+24);
                a0=_mm256_fmadd_ps(x0,w0,a0);a1=_mm256_fmadd_ps(x1,w0,a1);
                a2=_mm256_fmadd_ps(x2,w0,a2);a3=_mm256_fmadd_ps(x3,w0,a3);
                b0=_mm256_fmadd_ps(x0,w1,b0);b1=_mm256_fmadd_ps(x1,w1,b1);
                b2=_mm256_fmadd_ps(x2,w1,b2);b3=_mm256_fmadd_ps(x3,w1,b3);
            }
            const __m256 ba=_mm256_set1_ps(b[oc]),bb=_mm256_set1_ps(b[oc+1]),zero=_mm256_setzero_ps();
            a0=_mm256_add_ps(a0,ba);a1=_mm256_add_ps(a1,ba);a2=_mm256_add_ps(a2,ba);a3=_mm256_add_ps(a3,ba);
            b0=_mm256_add_ps(b0,bb);b1=_mm256_add_ps(b1,bb);b2=_mm256_add_ps(b2,bb);b3=_mm256_add_ps(b3,bb);
            if(relu) {a0=_mm256_max_ps(a0,zero);a1=_mm256_max_ps(a1,zero);a2=_mm256_max_ps(a2,zero);a3=_mm256_max_ps(a3,zero);
                b0=_mm256_max_ps(b0,zero);b1=_mm256_max_ps(b1,zero);b2=_mm256_max_ps(b2,zero);b3=_mm256_max_ps(b3,zero);}
            _mm256_storeu_ps(y+oc*K+k,a0);_mm256_storeu_ps(y+oc*K+k+8,a1);
            _mm256_storeu_ps(y+oc*K+k+16,a2);_mm256_storeu_ps(y+oc*K+k+24,a3);
            _mm256_storeu_ps(y+(oc+1)*K+k,b0);_mm256_storeu_ps(y+(oc+1)*K+k+8,b1);
            _mm256_storeu_ps(y+(oc+1)*K+k+16,b2);_mm256_storeu_ps(y+(oc+1)*K+k+24,b3);
        }
        const __m256i mask=_mm256_set_epi32(0,0,0,0,-1,-1,-1,-1);
        for(;k<K;k+=8) {
            __m256 a=_mm256_setzero_ps(),bb=a;
            for(int ic=0;ic<cin;++ic) {
                const __m256 v=k+8<=K?_mm256_loadu_ps(x+ic*K+k):_mm256_maskload_ps(x+ic*K+k,mask);
                a=_mm256_fmadd_ps(v,_mm256_set1_ps(w[oc*cin+ic]),a);
                bb=_mm256_fmadd_ps(v,_mm256_set1_ps(w[(oc+1)*cin+ic]),bb);
            }
            a=_mm256_add_ps(a,_mm256_set1_ps(b[oc]));bb=_mm256_add_ps(bb,_mm256_set1_ps(b[oc+1]));
            if(relu) {a=_mm256_max_ps(a,_mm256_setzero_ps());bb=_mm256_max_ps(bb,_mm256_setzero_ps());}
            if(k+8<=K) {_mm256_storeu_ps(y+oc*K+k,a);_mm256_storeu_ps(y+(oc+1)*K+k,bb);}
            else {_mm256_maskstore_ps(y+oc*K+k,mask,a);_mm256_maskstore_ps(y+(oc+1)*K+k,mask,bb);}
        }
    }
}

struct Pointwise {
    bool relu;
    explicit Pointwise(const OrtKernelInfo* info):relu(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("relu")!=0) {}
    void run(Ort::KernelContext& ctx, OrtKernelContext*) {
        auto x=ctx.GetInput(0),w=ctx.GetInput(1),b=ctx.GetInput(2);
        auto shape=w.GetTensorTypeAndShapeInfo().GetShape();
        if(shape.size()!=3||shape[2]!=1||shape[0]<1||shape[0]>64||shape[1]<1||shape[1]>64)
            throw std::invalid_argument("Invalid pointwise weights");
        int cout=int(shape[0]),cin=int(shape[1]); check(x,{1,cin,K});check(b,{cout});
        auto out=ctx.GetOutput(0,{1,cout,K});
        pointwise(x.GetTensorData<float>(),w.GetTensorData<float>(),b.GetTensorData<float>(),out.GetTensorMutableData<float>(),cin,cout,relu);
    }
};

template<class Impl> struct Kernel {
    Impl impl;
    explicit Kernel(const OrtKernelInfo* info):impl(info) {}
    OrtStatus* ComputeV2(OrtKernelContext* raw) noexcept {
        try { Ort::KernelContext ctx(raw); impl.run(ctx,raw); return nullptr; }
        catch(const std::exception& e) {return Ort::GetApi().CreateStatus(ORT_FAIL,e.what());}
        catch(...) {return Ort::GetApi().CreateStatus(ORT_FAIL,"Student fast operator failed");}
    }
};
template<class Impl, int Inputs, int Outputs> struct Operator : Ort::CustomOpBase<Operator<Impl,Inputs,Outputs>,Kernel<Impl>,true> {
    const char* name;
    explicit Operator(const char* n):name(n) {}
    const char* GetName() const {return name;}
    size_t GetInputTypeCount() const {return Inputs;}
    size_t GetOutputTypeCount() const {return Outputs;}
    ONNXTensorElementDataType GetInputType(size_t) const {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    OrtStatus* CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** result) const noexcept {
        try {*result=new Kernel<Impl>(info); return nullptr;}
        catch(const std::exception& e) {return api.CreateStatus(ORT_FAIL,e.what());}
        catch(...) {return api.CreateStatus(ORT_FAIL,"Cannot create student kernel");}
    }
};
}
extern "C" __declspec(dllexport) OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base) {
    const OrtApi* api=base->GetApi(ORT_API_VERSION);
    if(!api) return base->GetApi(1)->CreateStatus(ORT_FAIL,"ORT API20 required");
    if(!StudentFastSupported()) return api->CreateStatus(ORT_FAIL,"OS-enabled AVX2 and FMA required");
    Ort::InitApi(api);
    try {
        static const bool initialized=[]() {memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);return true;}();
        static Operator<Features,3,2> features("StudentFeatures");
        static Operator<Film,3,1> film_op("StudentFilm");
        static Operator<Project,5,1> project("StudentProject");
        static Operator<Output,4,1> output("StudentOutput");
        static Operator<Depthwise,3,1> depthwise("StudentDepthwise");
        static Operator<Pointwise,3,1> pointwise_op("StudentPointwise");
        static Operator<Executor,35,1> executor("StudentExecutor");
        static Operator<Core,33,1> core("StudentCore");
        static Ort::CustomOpDomain domain=[]() { Ort::CustomOpDomain d("local.student");
            d.Add(&features); d.Add(&film_op); d.Add(&project); d.Add(&output); d.Add(&depthwise); d.Add(&pointwise_op); d.Add(&executor); d.Add(&core); return d; }();
        return api->AddCustomOpDomain(options,domain);
    } catch(const std::exception& e) {return api->CreateStatus(ORT_FAIL,e.what());}
}
