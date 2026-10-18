#ifndef AI_ONNX_ENGINE_H
#define AI_ONNX_ENGINE_H
#include "feature_builder.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Backend must enforce reviewed model hash, float32 input [1,7,K,2] and
 * output [1,2,K,14], and contain all C++ exceptions within the callback.
 * Output is normalized, contiguous channel-major; capacities are floats. */
typedef ai_status (*ai_engine_run_fn)(void *context, const float *features,
    size_t carriers, float *prediction, size_t prediction_capacity);
typedef struct { void *context; ai_engine_run_fn run; } ai_onnx_engine;
/* Initializes a disabled backend: it never pretends to run the model. */
void ai_engine_disable(ai_onnx_engine *engine);
#ifdef __cplusplus
}
#endif
#endif
