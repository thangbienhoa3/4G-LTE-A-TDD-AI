#ifndef AI_FEATURE_BUILDER_H
#define AI_FEATURE_BUILDER_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { AI_FEATURES = 7, AI_PILOTS = 2, AI_SYMBOLS = 14, AI_MAX_CARRIERS = 1200 };
typedef enum { AI_OK = 0, AI_INVALID = -1, AI_CAPACITY = -2,
               AI_UNAVAILABLE = -3, AI_INFERENCE_FAILED = -4 } ai_status;
/* Physical channel samples: LS [carrier][pilot][I,Q], SRS [carrier][I,Q].
 * Counts are floats, not bytes. SRS must already be aligned to allocated carriers.
 * Context uses dB, Hz, ms; no implicit conversion from FlexRAN API units. */
typedef struct {
    size_t carriers;
    const float *ls_iq;
    size_t ls_count;
    const float *srs_iq;
    size_t srs_count;
    float snr_db, doppler_hz, srs_age_ms;
} ai_feature_input;
/* Packs contiguous float32 [1,7,K,2]; returns full-allocation LS RMS.
 * Input and output storage must not alias. Rejects unsupported context ranges. */
ai_status ai_build_features(const ai_feature_input *input, float *features,
                            size_t capacity, float *ls_rms);
#ifdef __cplusplus
}
#endif
#endif
