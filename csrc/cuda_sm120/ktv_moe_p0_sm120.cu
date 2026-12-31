#include "ktv_moe_p0_sm120.hpp"
#include "ktv_pdl.cuh"

#include <cuda_fp8.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

static constexpr int FP4_SHIFT_BITS = 2;

static inline float h_e8m0(uint8_t e) {
    if (e == 0) return 0.0f;
    uint32_t bits = ((uint32_t)e) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* SM120 non-allocating streaming load for cold expert weights (preserves L1 for activations) */
__device__ __forceinline__ uint4 ld128_streaming(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

/* SM120 L2 hardware prefetch hint for upcoming K-tile weights */
__device__ __forceinline__ void sm120_prefetch_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
/*
 * SM120 Native Hardware FP4 -> B8 Nibble Unpack:
 * Reads 4 x (8 rows x 16 FP4) from 16B-padded .b4x16_p64 SMEM containers
 * (low 8B = 16 packed FP4, high 8B = pad) directly into 4 u32 registers.
 */
__device__ __forceinline__ void sm120_ldmatrix_b4x16_p64_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n16.x4.shared::cta.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_addr));
    a0 <<= FP4_SHIFT_BITS;
    a1 <<= FP4_SHIFT_BITS;
    a2 <<= FP4_SHIFT_BITS;
    a3 <<= FP4_SHIFT_BITS;
}

/*
 * Swap-AB SM120 Block-Scaled MMA:
 *   A = MXFP4 (E2M1) weights [M=16, K=32]
 *   B = MXFP8 (E4M3) tokens  [N=8,  K=32]
 *   D = FP32 accumulator     [16, 8]
 * Eliminates 87% zero-padding waste for M_tokens in 1..8!
 */
__device__ __forceinline__ void sm120_mma_swap_ab_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid
) {
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"(bid), "h"(z),
          "r"(sfb), "h"(bid), "h"(z));
}
#endif

/*
 * Swap-AB SM120 Block-Scaled MXFP4 MoE GEMM Kernel (count = 1..8 tokens/expert):
 *   Grid: (N_out / 64, n_experts), Block: 128 threads (4 warps, 16 output rows/warp).
 *   Uses SM120 hardware ldmatrix.b8x16.b4x16_p64 + mxf8f6f4 Swap-AB MMA + PDL!
 *   Layout:
 *     W_fp4    : [n_experts, N_out, K/2] uint8 packed E2M1
 *     W_scales : [n_experts, N_out, K/32] uint8 UE8M0
 *     X_fp8    : [M_tok, K] uint8 E4M3FN
 *     X_scales : [M_tok, K/32] uint8 UE8M0
 *     Y_out    : [n_experts, M_tok, N_out] float32
 */
__global__ void ktv_swap_ab_mxfp4_moe_sm120_kernel(
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scales,
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_scales,
    float* __restrict__ Y_out,
    int M_tok,
    int N_out,
    int K
) {
    ktv_pdl_wait();
    const int e = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    if (row_base >= N_out) return;

    const int n_kblk = K >> 5;
    const uint8_t* we = W_fp4 + (size_t)e * N_out * (K >> 1);
    const uint8_t* se = W_scales + (size_t)e * N_out * n_kblk;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    /*
     * 2-stage ping-pong SMEM containers for hardware ldmatrix.b8x16.b4x16_p64:
     * Cuts __syncthreads() in half (1 barrier/K-block instead of 2) while overlapping
     * SM120 L2 prefetch 2 K-blocks ahead with active mxf8f6f4 Tensor Core MMA.
     */
    __shared__ uint64_t s_w_p64[2][4][32][2]; /* [stage][warp][32 x 16B containers] */
    __shared__ uint32_t s_x[2][8][8];         /* [stage][8 tokens][32B = 8 u32] */
    __shared__ uint8_t  s_xs[2][8];           /* [stage][8 tokens] UE8M0 scale */
    __shared__ uint8_t  s_ws[2][4][16];       /* [stage][warp][16 rows] UE8M0 scale */

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r_lo = lane & 15;
    const int kh = lane >> 4; /* 0 or 1 */
    const int g = lane >> 2;
    const int tg = lane & 3;
    const uint32_t smem_w_addr[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_p64[0][warp_id][lane][0])),
        static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_p64[1][warp_id][lane][0])),
    };

    for (int kb = 0; kb < n_kblk; ++kb) {
        const int st = kb & 1;

        /* Issue L2 prefetch 2 K-blocks ahead to hide GDDR7 latency */
        if (kb + 2 < n_kblk && kh == 0) {
            sm120_prefetch_l2(we + (size_t)(row_base + r_lo) * (K >> 1) + ((kb + 2) << 4));
        }

        /* Cooperative load of B (8 tokens x 32B) into ping-pong SMEM stage */
        if (threadIdx.x < 64) {
            int t = threadIdx.x >> 3;
            int w = threadIdx.x & 7;
            if (t < M_tok) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(X_fp8 + (size_t)t * K + (kb << 5));
                s_x[st][t][w] = xp[w];
            } else {
                s_x[st][t][w] = 0u;
            }
        }
        if (threadIdx.x < 8) {
            s_xs[st][threadIdx.x] = (threadIdx.x < M_tok) ? X_scales[(size_t)threadIdx.x * n_kblk + kb] : 0u;
        }

        /* Per-warp streaming load of 16 weight rows x 16B into .b4x16_p64 SMEM containers */
        {
            const uint64_t* wp = reinterpret_cast<const uint64_t*>(
                we + (size_t)(row_base + r_lo) * (K >> 1) + (kb << 4) + (kh << 3)
            );
            s_w_p64[st][warp_id][lane][0] = __ldg(wp);
            s_w_p64[st][warp_id][lane][1] = 0ULL;
            if (lane < 16) {
                s_ws[st][warp_id][lane] = __ldg(&se[(size_t)(row_base + lane) * n_kblk + kb]);
            }
        }
        __syncthreads();

        /* Hardware SM120 FP4 unpack via ldmatrix.b8x16.b4x16_p64 + <<2 */
        uint32_t a0, a1, a2, a3;
        sm120_ldmatrix_b4x16_p64_x4(a0, a1, a2, a3, smem_w_addr[st]);

        uint32_t b0 = s_x[st][g][tg];
        uint32_t b1 = s_x[st][g][tg + 4];
        uint32_t sfa = (uint32_t)s_ws[st][warp_id][g + ((tg & 1) << 3)];
        uint32_t sfb = (uint32_t)s_xs[st][g];

        sm120_mma_swap_ab_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb, 0);
    }

    /* Store FP32 output D[16, 8] -> Y_out[e, tok, row]:
     * In m16n8k32: d0=(g, 2*tg), d1=(g, 2*tg+1), d2=(g+8, 2*tg), d3=(g+8, 2*tg+1) */
    int t0 = tg * 2;
    int t1 = t0 + 1;
    float* ye = Y_out + (size_t)e * M_tok * N_out;
    if (t0 < M_tok) {
        ye[(size_t)t0 * N_out + row_base + g]     = d0;
        ye[(size_t)t0 * N_out + row_base + g + 8] = d2;
    }
    if (t1 < M_tok) {
        ye[(size_t)t1 * N_out + row_base + g]     = d1;
        ye[(size_t)t1 * N_out + row_base + g + 8] = d3;
    }
#else
    /* Fallback for non-SM120 compile targets */
    for (int r = lane; r < 16; r += 32) {
        for (int t = 0; t < M_tok; ++t) {
            Y_out[(size_t)e * M_tok * N_out + (size_t)t * N_out + row_base + r] = 0.0f;
        }
    }
#endif
    ktv_pdl_trigger();
}

/* Simple streaming consumer kernel for Cold-Expert Staging Pool benchmark */
__global__ void ktv_cold_expert_touch_kernel(
    const uint4* __restrict__ w_slab,
    uint32_t* __restrict__ sink,
    size_t n_u4
) {
    ktv_pdl_wait();
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = ld128_streaming(&w_slab[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0) sink[0] = acc;
    ktv_pdl_trigger();
}

} // namespace

extern "C" {

KtvMoeP0BenchResult ktv_moe_p0_verify_and_bench(int n_experts, int hidden_size, int inter_size) {
    KtvMoeP0BenchResult res;
    memset(&res, 0, sizeof(res));
    cudaSetDevice(0);

    const int N_out = inter_size;
    const int K = hidden_size;
    const int n_kblk = K >> 5;
    const size_t w_bytes = (size_t)n_experts * N_out * (K >> 1);
    const size_t ws_bytes = (size_t)n_experts * N_out * n_kblk;
    const size_t x_bytes = (size_t)8 * K;
    const size_t xs_bytes = (size_t)8 * n_kblk;
    const size_t y_bytes = (size_t)n_experts * 8 * N_out * sizeof(float);

    uint8_t* h_w = (uint8_t*)malloc(w_bytes);
    uint8_t* h_ws = (uint8_t*)malloc(ws_bytes);
    uint8_t* h_x = (uint8_t*)malloc(x_bytes);
    uint8_t* h_xs = (uint8_t*)malloc(xs_bytes);
    float* h_y = (float*)malloc(y_bytes);

    /* Deterministic pseudo-random MXFP4 weights & MXFP8 activations */
    uint32_t rng = 0x12345678u;
    auto next_u8 = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return (uint8_t)(rng >> 24);
    };
    for (size_t i = 0; i < w_bytes; ++i) h_w[i] = next_u8();
    for (size_t i = 0; i < ws_bytes; ++i) h_ws[i] = (uint8_t)(124 + (next_u8() & 3)); /* 2^-3 .. 2^0 */
    for (size_t i = 0; i < x_bytes; ++i) {
        /* Safe E4M3FN values in [-1.5, 1.5] (avoid NaN 0x7F/0xFF) */
        float v = ((float)((int)(next_u8() & 15) - 8)) * 0.125f;
        __nv_fp8_e4m3 f8(v);
        h_x[i] = *(const uint8_t*)&f8;
    }
    for (size_t i = 0; i < xs_bytes; ++i) h_xs[i] = (uint8_t)(125 + (next_u8() & 3));

    uint8_t *d_w = nullptr, *d_ws = nullptr, *d_x = nullptr, *d_xs = nullptr;
    float* d_y = nullptr;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_ws, ws_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_xs, xs_bytes) != cudaSuccess ||
        cudaMalloc(&d_y, y_bytes) != cudaSuccess) {
        fprintf(stderr, "[ktv_moe_p0] cudaMalloc OOM (free VRAM insufficient)\n");
        if (d_w) cudaFree(d_w); if (d_ws) cudaFree(d_ws);
        if (d_x) cudaFree(d_x); if (d_xs) cudaFree(d_xs); if (d_y) cudaFree(d_y);
        free(h_w); free(h_ws); free(h_x); free(h_xs); free(h_y);
        return res;
    }
    cudaMemcpy(d_w, h_w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, h_ws, ws_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xs, h_xs, xs_bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    dim3 grid(N_out / 64, n_experts);
    dim3 block(128);

    /* 1. Accuracy check at M=8 against exact CPU reference (spot-check expert 0, all 8 tokens x 64 rows) */
    ktv_launch_pdl(ktv_swap_ab_mxfp4_moe_sm120_kernel, grid, block, 0, stream,
                   d_w, d_ws, d_x, d_xs, d_y, 8, N_out, K);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_y, d_y, y_bytes, cudaMemcpyDeviceToHost);

    static const float H_E2M1[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int t = 0; t < 8; ++t) {
        for (int r = 0; r < 64; ++r) {
            double ref = 0.0;
            for (int kb = 0; kb < n_kblk; ++kb) {
                float sw = h_e8m0(h_ws[(size_t)r * n_kblk + kb]);
                float sx = h_e8m0(h_xs[(size_t)t * n_kblk + kb]);
                double bsum = 0.0;
                for (int j = 0; j < 32; ++j) {
                    int k = (kb << 5) + j;
                    uint8_t pb = h_w[(size_t)r * (K >> 1) + (k >> 1)];
                    int nib = (k & 1) ? ((pb >> 4) & 0xF) : (pb & 0xF);
                    __nv_fp8_e4m3 f8;
                    uint8_t raw8 = h_x[(size_t)t * K + k];
                    memcpy(&f8, &raw8, 1);
                    bsum += (double)H_E2M1[nib] * (double)(float)f8;
                }
                ref += bsum * (double)sw * (double)sx;
            }
            double got = (double)h_y[(size_t)t * N_out + r];
            double e = fabs(got - ref);
            if (e > max_err) max_err = e;
            dot += got * ref; na += got * got; nb += ref * ref;
        }
    }
    res.swap_ab_max_err = max_err;
    res.swap_ab_cos_sim = (na > 0 && nb > 0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;

    /* 2. Benchmark Swap-AB M=1 vs M=8 (cold-ish weight stream bandwidth) */
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int ITERS = 100;
    const double total_w_gb = (double)(w_bytes + ws_bytes) / 1e9;

    for (int i = 0; i < 10; ++i)
        ktv_launch_pdl(ktv_swap_ab_mxfp4_moe_sm120_kernel, grid, block, 0, stream,
                       d_w, d_ws, d_x, d_xs, d_y, 1, N_out, K);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < ITERS; ++i)
        ktv_launch_pdl(ktv_swap_ab_mxfp4_moe_sm120_kernel, grid, block, 0, stream,
                       d_w, d_ws, d_x, d_xs, d_y, 1, N_out, K);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms1 = 0.0f; cudaEventElapsedTime(&ms1, e0, e1);
    res.swap_ab_m1_us = (ms1 * 1000.0) / ITERS;
    res.swap_ab_m1_gbps = total_w_gb / (res.swap_ab_m1_us * 1e-6);

    for (int i = 0; i < 10; ++i)
        ktv_launch_pdl(ktv_swap_ab_mxfp4_moe_sm120_kernel, grid, block, 0, stream,
                       d_w, d_ws, d_x, d_xs, d_y, 8, N_out, K);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < ITERS; ++i)
        ktv_launch_pdl(ktv_swap_ab_mxfp4_moe_sm120_kernel, grid, block, 0, stream,
                       d_w, d_ws, d_x, d_xs, d_y, 8, N_out, K);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms8 = 0.0f; cudaEventElapsedTime(&ms8, e0, e1);
    res.swap_ab_m8_us = (ms8 * 1000.0) / ITERS;
    res.swap_ab_m8_gbps = total_w_gb / (res.swap_ab_m8_us * 1e-6);

    /* 3. Benchmark Hardware CE Cold-Expert Staging Pool vs Naive SM Zero-Copy UVA (64 MiB cold experts) */
    const size_t cold_bytes = 64ULL * 1024ULL * 1024ULL;
    const size_t slab_bytes = 16ULL * 1024ULL * 1024ULL;
    const int n_slabs = (int)(cold_bytes / slab_bytes);
    void* h_cold = nullptr;
    cudaHostAlloc(&h_cold, cold_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    memset(h_cold, 0x3C, cold_bytes);
    void* d_uva = nullptr;
    cudaHostGetDevicePointer(&d_uva, h_cold, 0);
    uint4* d_slab[2];
    cudaMalloc(&d_slab[0], slab_bytes);
    cudaMalloc(&d_slab[1], slab_bytes);
    uint32_t* d_sink;
    cudaMalloc(&d_sink, sizeof(uint32_t));

    /* Naive SM zero-copy UVA reads */
    ktv_cold_expert_touch_kernel<<<256, 256, 0, stream>>>((const uint4*)d_uva, d_sink, cold_bytes / sizeof(uint4));
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int it = 0; it < 10; ++it)
        ktv_cold_expert_touch_kernel<<<256, 256, 0, stream>>>((const uint4*)d_uva, d_sink, cold_bytes / sizeof(uint4));
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms_uva = 0.0f; cudaEventElapsedTime(&ms_uva, e0, e1);
    res.naive_uva_ms = ms_uva / 10.0;

    /* Hardware CE Double-Buffered Staging Pool overlapped with SM compute */
    cudaStream_t s_ce;
    int low_p, high_p;
    cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
    cudaStreamCreateWithPriority(&s_ce, cudaStreamNonBlocking, high_p);
    cudaEvent_t ready[2], done[2];
    for (int i = 0; i < 2; ++i) {
        cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming);
    }

    cudaEventRecord(e0, stream);
    for (int it = 0; it < 10; ++it) {
        for (int s = 0; s < n_slabs; ++s) {
            int slot = s & 1;
            if (it > 0 || s >= 2) cudaStreamWaitEvent(s_ce, done[slot], 0);
            cudaMemcpyAsync(d_slab[slot], (const uint8_t*)h_cold + (size_t)s * slab_bytes,
                            slab_bytes, cudaMemcpyHostToDevice, s_ce);
            cudaEventRecord(ready[slot], s_ce);
            cudaStreamWaitEvent(stream, ready[slot], 0);
            ktv_launch_pdl(ktv_cold_expert_touch_kernel, dim3(256), dim3(256), 0, stream,
                           (const uint4*)d_slab[slot], d_sink, slab_bytes / sizeof(uint4));
            cudaEventRecord(done[slot], stream);
        }
    }
    cudaStreamSynchronize(s_ce);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms_ce = 0.0f; cudaEventElapsedTime(&ms_ce, e0, e1);
    res.ce_staged_ms = ms_ce / 10.0;
    res.ce_speedup = (res.ce_staged_ms > 0) ? (res.naive_uva_ms / res.ce_staged_ms) : 0.0;
    res.ce_staged_gbps = ((double)cold_bytes / 1e9) / (res.ce_staged_ms * 1e-3);

    res.ok = (res.swap_ab_cos_sim > 0.99999) ? 1 : 0;

    for (int i = 0; i < 2; ++i) { cudaEventDestroy(ready[i]); cudaEventDestroy(done[i]); cudaFree(d_slab[i]); }
    cudaStreamDestroy(s_ce);
    cudaFree(d_sink); cudaFreeHost(h_cold);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaStreamDestroy(stream);
    cudaFree(d_w); cudaFree(d_ws); cudaFree(d_x); cudaFree(d_xs); cudaFree(d_y);
    free(h_w); free(h_ws); free(h_x); free(h_xs); free(h_y);
    return res;
}

} // extern "C"
