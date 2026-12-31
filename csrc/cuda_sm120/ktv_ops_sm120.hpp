#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../common/ktv_mailbox.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtvOpsVerifyResult {
    int ok;
    double rmsnorm_err;
    double fp8_gemm_cos;
    double mhc_rowsum_err;
    double mhc_colsum_err;
    double rope_inv_err;
    double router_weight_sum;
    double attn_sink_sum;
} KtvOpsVerifyResult;

/* Verify all 7 DS4.1-1214 SM120 CUDA core operators on real silicon:
 * RMSNorm(eps=1e-20), FP8 [32x32] Block-Scaled GEMM, mHC Sinkhorn-20,
 * YaRN RoPE fwd+inv, sqrtsoftplus Top-6 Router, SWA+CSA2 Attn with attn_sink, BF16 LM Head. */
KtvOpsVerifyResult ktv_cuda_verify_ds41_ops(void);

#ifdef __cplusplus
}
#endif
