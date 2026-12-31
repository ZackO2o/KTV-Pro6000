#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtvMoeP0BenchResult {
    int ok;
    double swap_ab_m1_us;
    double swap_ab_m1_gbps;
    double swap_ab_m8_us;
    double swap_ab_m8_gbps;
    double swap_ab_max_err;
    double swap_ab_cos_sim;
    double naive_uva_ms;
    double ce_staged_ms;
    double ce_speedup;
    double ce_staged_gbps;
} KtvMoeP0BenchResult;

/*
 * Verify & benchmark KTV SM120 P0 Goldmine kernels on real Blackwell silicon:
 *  1. Swap-AB Block-Scaled SM120 Tensor Core MXFP4 GEMM
 *     (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.e2m1.e4m3
 *      with hardware ldmatrix.b8x16.b4x16_p64 + FP4_SHIFT_BITS=2 + Blackwell PDL)
 *     at M=1 vs M=8 (verifying 8 tokens for the price of 1 & cosine similarity).
 *  2. Hardware Copy-Engine Async Cold-Expert Staging Pool vs Naive SM Zero-Copy UVA
 *     (double-buffered GDDR7 scratch slab + high-priority CE stream overlapped with compute).
 */
KtvMoeP0BenchResult ktv_moe_p0_verify_and_bench(int n_experts, int hidden_size, int inter_size);

#ifdef __cplusplus
}
#endif
