#include "subband.h"
extern "C" ai_status ai_fullband_width(size_t rb_count, size_t *carriers)
{
    if (!carriers || !rb_count || rb_count > AI_MAX_CARRIERS/12)
        return AI_INVALID;
    *carriers = rb_count*12;
    return AI_OK;
}
