#ifndef AI_CHANNEL_ESTIMATOR_H
#define AI_CHANNEL_ESTIMATOR_H
#include "onnx_engine.h"
#ifdef AI_WITH_FLEXRAN
#include "lte_bs_rx_def.h"
#include "lte_bs_rx_ext.h"
#include "lte_bs_rx_priv.h"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Caller owns one workspace per worker. All buffers must be disjoint.
 * No allocation/session creation occurs in the inference path. */
typedef struct {
    float *features;
    size_t feature_capacity;
    float *prediction;
    size_t prediction_capacity;
} ai_workspace;
/* Physical output [2,K,14]. On failure output remains unchanged, allowing
 * the caller to retain its traditional estimator result. K must be PRB-aligned.
 * Returns AI_UNAVAILABLE until a validated ONNX backend is bound. */
ai_status ai_estimate(const ai_onnx_engine *engine, const ai_feature_input *input,
    ai_workspace *workspace, float *output, size_t output_capacity);
#ifdef AI_WITH_FLEXRAN
/* prepare must be read-only, supply valid borrowed physical LS/SRS buffers and
 * reject unsupported CP, allocation, MIMO, hopping and missing SRS.
 * commit must validate all destinations BEFORE writing, and leave both
 * data_params and data_ptrs unchanged on error. No ownership transfer. */
typedef struct {
    void *context;
    ai_status (*prepare)(void *, const LTE_BS_RX_COMMON_PARAMS *,
        const LTE_BS_RX_DATA_PARAMS *, const LTE_BS_RX_DATA_PTRS *,
        size_t user, size_t antenna, ai_feature_input *);
    ai_status (*commit)(void *, const LTE_BS_RX_COMMON_PARAMS *,
        LTE_BS_RX_DATA_PARAMS *, LTE_BS_RX_DATA_PTRS *,
        size_t user, size_t antenna, const float *, size_t carriers);
} ai_flexran_adapter;
/* Call after traditional LS/SRS preparation and before equalization.
 * DATA_PTRS is an output destination; prepare may borrow existing buffers
 * because these declarations alone cannot provide the seven model features. */
ai_status ai_flexran_estimate(const ai_onnx_engine *, ai_workspace *,
    const ai_flexran_adapter *, const LTE_BS_RX_COMMON_PARAMS *,
    LTE_BS_RX_DATA_PARAMS *, LTE_BS_RX_DATA_PTRS *, size_t user, size_t antenna,
    float *staging_output, size_t staging_capacity);
#endif
#ifdef __cplusplus
}
#endif
#endif
