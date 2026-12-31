#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtvLoraVerifyResult {
    int ok;
    double dynamic_cos;
    double dynamic_max_err;
    double dynamic_40l_ms;
    double merge_cos;
    double merge_max_err;
    double merge_40l_ms;
} KtvLoraVerifyResult;

/* Verify BOTH SM120 LoRA execution modes on real RTX PRO 6000 silicon:
 *   1. Dynamic bypass (`y += scale * (x @ A^T) @ B^T`, r=32, 40L x wo_b + shared.w2)
 *   2. Load-time FP8 [32x32] UE8M0 merge & exact block-amax requantization (`W' = W + scale*B@A`) */
KtvLoraVerifyResult ktv_cuda_verify_lora_sm120(void);

#ifdef __cplusplus
}
#endif
