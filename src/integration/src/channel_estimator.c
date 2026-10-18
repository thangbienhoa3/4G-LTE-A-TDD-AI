#include "channel_estimator.h"
#include <math.h>
#include <string.h>
ai_status ai_estimate(const ai_onnx_engine *engine, const ai_feature_input *input,
    ai_workspace *work, float *output, size_t output_capacity)
{
    size_t i, count;
    float rms;
    ai_status status;
    if (!engine || !input || !work || !work->features ||
        !work->prediction || !output || !input->carriers ||
        input->carriers > AI_MAX_CARRIERS || input->carriers % 12)
        return AI_INVALID;
    count = 2*input->carriers*AI_SYMBOLS;
    if (output_capacity < count || work->prediction_capacity < count)
        return AI_CAPACITY;
    if (!engine->run) return AI_UNAVAILABLE;
    status = ai_build_features(input, work->features, work->feature_capacity, &rms);
    if (status != AI_OK) return status;
    status = engine->run(engine->context, work->features, input->carriers,
                         work->prediction, work->prediction_capacity);
    if (status != AI_OK) return status;
    /* Validate every value before committing any output to the caller. */
    for (i = 0; i < count; ++i)
        if (!isfinite(work->prediction[i]) ||
            !isfinite(work->prediction[i]*rms)) return AI_INFERENCE_FAILED;
    for (i = 0; i < count; ++i) work->prediction[i] *= rms;
    memcpy(output, work->prediction, count*sizeof(float));
    return AI_OK;
}
#ifdef AI_WITH_FLEXRAN
ai_status ai_flexran_estimate(const ai_onnx_engine *engine, ai_workspace *work,
    const ai_flexran_adapter *adapter, const LTE_BS_RX_COMMON_PARAMS *common,
    LTE_BS_RX_DATA_PARAMS *params, LTE_BS_RX_DATA_PTRS *ptrs,
    size_t user, size_t antenna, float *staging, size_t capacity)
{
    ai_feature_input input = {0};
    ai_status status;
    if (!adapter || !adapter->prepare || !adapter->commit || !common ||
        !params || !ptrs || user >= MAX_NUM_PUSCH_LTE ||
        user >= params->numPUSCH || common->Nrx_antennas <= 0 ||
        antenna >= MAX_NUM_ANT_LTE || antenna >= (size_t)common->Nrx_antennas)
        return AI_INVALID;
    status = adapter->prepare(adapter->context, common, params, ptrs,
                              user, antenna, &input);
    if (status != AI_OK) return status;
    status = ai_estimate(engine, &input, work, staging, capacity);
    if (status != AI_OK) return status;
    return adapter->commit(adapter->context, common, params, ptrs,
                           user, antenna, staging, input.carriers);
}
#endif
