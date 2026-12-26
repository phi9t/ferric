#ifndef FERRIC_CUDA_GDN_H_
#define FERRIC_CUDA_GDN_H_

#include "ferric/cuda/status.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FerricGdnShape {
  int tokens, heads, key_dim, value_dim;
} FerricGdnShape;

typedef struct FerricGdnLayout {
  size_t qk, value, scalar, state, tape, partial_qk, partial_scalar;
} FerricGdnLayout;

/* Float element counts, all positive-sized logical dimensions. No allocation.
 * Overflow or CUDA grid unrepresentability returns INVALID_ARG.
 */
FerricCudaStatus ferric_gdn_layout(FerricGdnShape shape, FerricGdnLayout* out);

/* Device-resident GDN recurrence; q/k [T,H,K] already grouped/normalized,
 * v/y [T,H,V], beta/log_decay [T,H], state [H,V,K].
 * The tape [T+1,H,V,K] is caller-owned, including initial and final state.
 * All buffers must be disjoint and valid on the stream's CUDA device.
 * Asynchronous on the supplied CUDA stream (NULL means default).
 * The caller synchronizes before consuming host results or reclaiming buffers.
 */
FerricCudaStatus ferric_gdn_forward(FerricGdnShape shape, const float* q, const float* k,
                                    const float* v, const float* beta, const float* log_decay,
                                    const float* initial_state, float* tape, size_t tape_elements,
                                    float* y, void* stream);

/* Explicit reverse: final_state_grad and initial_state_grad are [H,V,K].
 * tape is the unchanged forward tape from the same logical input.
 * partial buffers [T,H,V,K] and [T,H,V] are scratch, separate for each gradient.
 * Outputs have same layouts as corresponding inputs; no implicit accumulation.
 */
FerricCudaStatus ferric_gdn_backward(FerricGdnShape shape, const float* q, const float* k,
                                     const float* v, const float* beta, const float* log_decay,
                                     const float* tape, size_t tape_elements, const float* dy,
                                     const float* final_state_grad, float* initial_state_grad,
                                     float* partial_q, float* partial_k, size_t partial_qk_elements,
                                     float* partial_beta, float* partial_decay,
                                     size_t partial_scalar_elements, float* dq, float* dk,
                                     float* dv, float* dbeta, float* dlog_decay, void* stream);

#ifdef __cplusplus
}
#endif
#endif
