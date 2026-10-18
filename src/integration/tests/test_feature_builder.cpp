#include "feature_builder.h"
#include <cassert>
#include <cmath>
#include <limits>
void test_features()
{
    float ls[48], srs[24], features[168], rms = 0;
    double power = 0;
    for (int i=0; i<48; ++i) { ls[i] = float(i+1); power += double(ls[i])*ls[i]; }
    for (int i=0; i<24; ++i) srs[i] = float(100+i);
    ai_feature_input in = {12, ls, 48, srs, 24, 12.5f, 150, 5.5f};
    assert(ai_build_features(&in,features,168,&rms)==AI_OK);
    assert(std::abs(rms-float(std::sqrt(power/24)))<1e-5f);
    for (int k=0; k<12; ++k) for (int p=0; p<2; ++p) {
        int i=2*k+p;
        assert(std::abs(features[i]-ls[2*i]/rms)<1e-6f);
        assert(std::abs(features[24+i]-ls[2*i+1]/rms)<1e-6f);
        assert(std::abs(features[48+i]-srs[2*k]/rms)<1e-6f);
        assert(std::abs(features[72+i]-srs[2*k+1]/rms)<1e-6f);
        assert(features[96+i]==0.5f && features[120+i]==0.5f && features[144+i]==0.5f);
    }
    assert(ai_build_features(&in,features,167,&rms)==AI_CAPACITY);
    in.srs_age_ms=0; assert(ai_build_features(&in,features,168,&rms)==AI_INVALID);
    in.srs_age_ms=1; ls[0]=std::numeric_limits<float>::quiet_NaN();
    assert(ai_build_features(&in,features,168,&rms)==AI_INVALID);
    for (float &v : ls) v=0;
    for (float &v : srs) v=0;
    assert(ai_build_features(&in,features,168,&rms)==AI_OK && rms==1e-8f);
    srs[0]=std::numeric_limits<float>::max();
    assert(ai_build_features(&in,features,168,&rms)==AI_INVALID);
}