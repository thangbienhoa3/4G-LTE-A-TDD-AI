#ifndef AI_SUBBAND_H
#define AI_SUBBAND_H
#include "feature_builder.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Full allocation only in this first bridge. Cropped inference changes
 * GroupNorm statistics and requires an independently validated blending path. */
ai_status ai_fullband_width(size_t rb_count, size_t *carriers);
#ifdef __cplusplus
}
#endif
#endif
