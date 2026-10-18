#include "channel_estimator.h"
#include "subband.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
void test_features();
static ai_status fake_run(void *ctx, const float *, size_t k, float *out, size_t)
{
    int mode=*static_cast<int *>(ctx);
    if (mode==1) return AI_INFERENCE_FAILED;
    std::fill(out,out+28*k,0.5f);
    if (mode==2) out[28*k-1]=std::numeric_limits<float>::quiet_NaN();
    if (mode==3) out[28*k-1]=std::numeric_limits<float>::max();
    return AI_OK;
}
int main()
{
    test_features();
    float ls[48], srs[24], features[168], prediction[336], output[336];
    for (int i=0; i<24; ++i) { ls[2*i]=3; ls[2*i+1]=4; }
    std::fill(srs,srs+24,1.0f);
    ai_feature_input input={12,ls,48,srs,24,10,30,1};
    ai_workspace work={features,168,prediction,336};
    int mode=0;
    ai_onnx_engine engine={&mode,fake_run};
    assert(ai_estimate(&engine,&input,&work,output,336)==AI_OK);
    for (float v : output) assert(std::abs(v-2.5f)<1e-6f);
    for (mode=1; mode<=3; ++mode) {
        std::fill(output,output+336,77.0f);
        assert(ai_estimate(&engine,&input,&work,output,336)==AI_INFERENCE_FAILED);
        for (float v : output) assert(v==77);
    }
    assert(ai_estimate(&engine,&input,&work,output,335)==AI_CAPACITY);
    for (float v : output) assert(v==77);
    ai_engine_disable(&engine);
    assert(ai_estimate(&engine,&input,&work,output,336)==AI_UNAVAILABLE);
    for (float v : output) assert(v==77);
    size_t width=0;
    assert(ai_fullband_width(100,&width)==AI_OK && width==1200);
    assert(ai_fullband_width(101,&width)==AI_INVALID);
    puts("integration feature and estimator tests passed");
}