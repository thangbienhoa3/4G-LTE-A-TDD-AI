#include "feature_builder.h"
#include <math.h>
ai_status ai_build_features(const ai_feature_input *in, float *out,
                            size_t capacity, float *rms)
{
    size_t k, p, n;
    double power = 0.0;
    float scale;
    if (!in || !out || !rms || !in->ls_iq || !in->srs_iq ||
        !in->carriers || in->carriers > AI_MAX_CARRIERS) return AI_INVALID;
    n = in->carriers;
    if (in->ls_count < 4*n || in->srs_count < 2*n || capacity < 14*n)
        return AI_CAPACITY;
    if (!isfinite(in->snr_db) || in->snr_db < -5 || in->snr_db > 30 ||
        !isfinite(in->doppler_hz) || in->doppler_hz < 0 || in->doppler_hz > 300 ||
        !isfinite(in->srs_age_ms) || in->srs_age_ms < 1 || in->srs_age_ms > 10)
        return AI_INVALID;
    for (k = 0; k < 4*n; ++k) {
        if (!isfinite(in->ls_iq[k])) return AI_INVALID;
        power += (double)in->ls_iq[k] * in->ls_iq[k];
    }
    for (k = 0; k < 2*n; ++k)
        if (!isfinite(in->srs_iq[k])) return AI_INVALID;
    /* Complex RMS averages |H|^2 over K*2 pilot samples, not over I/Q. */
    scale = (float)fmax(sqrt(power / (2*n)), 1e-8);
    if (!isfinite(scale)) return AI_INVALID;
    for (k = 0; k < n; ++k) {
        for (p = 0; p < AI_PILOTS; ++p) {
            size_t i = k*AI_PILOTS+p;
            out[i] = in->ls_iq[2*i]/scale;
            out[2*n+i] = in->ls_iq[2*i+1]/scale;
            out[4*n+i] = in->srs_iq[2*k]/scale;
            out[6*n+i] = in->srs_iq[2*k+1]/scale;
            out[8*n+i] = (in->snr_db+5)/35;
            out[10*n+i] = in->doppler_hz/300;
            out[12*n+i] = (in->srs_age_ms-1)/9;
        }
    }
    for (k = 0; k < 14*n; ++k)
        if (!isfinite(out[k])) return AI_INVALID;
    *rms = scale;
    return AI_OK;
}
