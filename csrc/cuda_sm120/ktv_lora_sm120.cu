#include "ktv_lora_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

__device__ __forceinline__ float d_ue8m0_f32(uint8_t e) {
    if (e == 0xFF) return nanf("");
    if (e == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float(((uint32_t)e) << 23);
}

__device__ __forceinline__ uint8_t d_f32_to_ue8m0_ceil(float amax) {
    /* Map block amax -> smallest power-of-two UE8M0 exponent >= amax / 448.0f (E4M3 max). */
    float req = amax / 448.0f;
    if (req <= 1e-37f) return 1;
    uint32_t bits = __float_as_uint(req);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0 && exp < 254u) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return (uint8_t)exp;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/*
 * Mode A (Load-Time Merge): Exact FP32 merge of `W_fp8[out, in] + scale * (B[out, r] @ A[r, in])`
 * followed by exact [32x32] block-amax UE8M0 recomputation & F8_E4M3 requantization.
 * One CTA (256 threads) processes one 32x32 block (4 elements per thread) in shared memory.
 */
__global__ void ktv_lora_merge_fp8_block32_kernel(
    __nv_fp8_e4m3* __restrict__ W,   /* [out_dim, in_dim] in-place */
    uint8_t* __restrict__ S,         /* [out_dim/32, in_dim/32] in-place */
    const __nv_bfloat16* __restrict__ A, /* [rank, in_dim] */
    const __nv_bfloat16* __restrict__ B, /* [out_dim, rank] */
    int out_dim,
    int in_dim,
    int rank,
    float scale
) {
    int br = blockIdx.y; /* tile row (0..out_dim/32) */
    int bk = blockIdx.x; /* tile col (0..in_dim/32) */
    int r0 = br << 5;
    int k0 = bk << 5;
    if (r0 >= out_dim || k0 >= in_dim) return;

    int sb_k = in_dim >> 5;
    float old_sc = d_ue8m0_f32(S[br * sb_k + bk]);

    __shared__ float tile[1024]; /* 32x32 merged FP32 tile */
    __shared__ float s_amax[8];

    float local_max = 0.0f;
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        int lr = idx >> 5;
        int lk = idx & 31;
        int gr = r0 + lr;
        int gk = k0 + lk;

        float base_w = (float)W[(size_t)gr * in_dim + gk] * old_sc;
        float delta = 0.0f;
        for (int q = 0; q < rank; ++q) {
            delta = fmaf(__bfloat162float(B[(size_t)gr * rank + q]),
                         __bfloat162float(A[(size_t)q * in_dim + gk]),
                         delta);
        }
        float merged = base_w + scale * delta;
        tile[idx] = merged;
        local_max = fmaxf(local_max, fabsf(merged));
    }

    /* Reduce block amax across 8 warps */
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    if ((threadIdx.x & 31) == 0) s_amax[threadIdx.x >> 5] = local_max;
    __syncthreads();

    __shared__ float inv_new_sc;
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        for (int w = 0; w < 8; ++w) bm = fmaxf(bm, s_amax[w]);
        uint8_t ne = d_f32_to_ue8m0_ceil(bm);
        inv_new_sc = 1.0f / d_ue8m0_f32(ne);
        S[br * sb_k + bk] = ne;
    }
    __syncthreads();

    float inv = inv_new_sc;
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        int lr = idx >> 5;
        int lk = idx & 31;
        float qv = tile[idx] * inv;
        qv = fminf(fmaxf(qv, -448.0f), 448.0f);
        W[(size_t)(r0 + lr) * in_dim + (k0 + lk)] = __nv_fp8_e4m3(qv);
    }
}

/*
 * Mode B (Runtime Dynamic Bypass, Stage 1): `h[M, rank] = x[M, in_dim] @ A[rank, in_dim]^T`
 * 1 warp per rank row (r <= 64).
 */
__global__ void ktv_lora_dynamic_a_kernel(
    const float* __restrict__ X,         /* [M, in_dim] */
    const __nv_bfloat16* __restrict__ A, /* [rank, in_dim] */
    float* __restrict__ H,               /* [M, rank] */
    int M,
    int in_dim,
    int rank
) {
    int q = blockIdx.x * 4 + (threadIdx.x >> 5);
    int tok = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (q >= rank || tok >= M) return;

    const float* xt = X + (size_t)tok * in_dim;
    const __nv_bfloat16* aq = A + (size_t)q * in_dim;

    float acc = 0.0f;
    for (int k = lane; k < in_dim; k += 32) {
        acc = fmaf(xt[k], __bfloat162float(aq[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) H[(size_t)tok * rank + q] = acc;
}

/*
 * Mode B (Runtime Dynamic Bypass, Stage 2): `Y[M, out_dim] += scale * (H[M, rank] @ B[out_dim, rank]^T)`
 */
__global__ void ktv_lora_dynamic_b_add_kernel(
    const float* __restrict__ H,         /* [M, rank] */
    const __nv_bfloat16* __restrict__ B, /* [out_dim, rank] */
    float* __restrict__ Y,               /* [M, out_dim] in-place accumulate */
    int M,
    int out_dim,
    int rank,
    float scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (row >= out_dim || tok >= M) return;

    const float* ht = H + (size_t)tok * rank;
    const __nv_bfloat16* br = B + (size_t)row * rank;
    float acc = 0.0f;
    for (int q = 0; q < rank; ++q) {
        acc = fmaf(ht[q], __bfloat162float(br[q]), acc);
    }
    Y[(size_t)tok * out_dim + row] += scale * acc;
}

__global__ void fp8_ref_gemv_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int out_dim,
    int in_dim
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= out_dim) return;
    int sb_k = in_dim >> 5;
    const __nv_fp8_e4m3* w_row = W + (size_t)row * in_dim;
    const uint8_t* s_row = S + (size_t)(row >> 5) * sb_k;
    float acc = 0.0f;
    for (int bk = 0; bk < sb_k; ++bk) {
        float sc = d_ue8m0_f32(s_row[bk]);
        int k = (bk << 5) + lane;
        acc = fmaf((float)w_row[k] * sc, X[k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) Y[row] = acc;
}

} // namespace

extern "C" {

KtvLoraVerifyResult ktv_cuda_verify_lora_sm120(void) {
    KtvLoraVerifyResult res;
    memset(&res, 0, sizeof(res));

    /* Test exact DS4.1-1214 `attn.wo_b` shape: [5120, 8192] with rank=32 (`spellbreak` config!) */
    const int out_dim = 5120;
    const int in_dim = 8192;
    const int rank = 32;
    const float scale = 1.0f; /* alpha=32 / r=32 = 1.0 */

    const size_t w_sz = (size_t)out_dim * in_dim;
    const size_t s_sz = (size_t)(out_dim / 32) * (in_dim / 32);

    __nv_fp8_e4m3* h_W = (__nv_fp8_e4m3*)malloc(w_sz);
    uint8_t* h_S = (uint8_t*)malloc(s_sz);
    __nv_bfloat16* h_A = (__nv_bfloat16*)malloc((size_t)rank * in_dim * 2);
    __nv_bfloat16* h_B = (__nv_bfloat16*)malloc((size_t)out_dim * rank * 2);
    float* h_X = (float*)malloc((size_t)in_dim * 4);
    float* h_Y_base = (float*)malloc((size_t)out_dim * 4);
    float* h_Y_dyn = (float*)malloc((size_t)out_dim * 4);
    float* h_Y_mrg = (float*)malloc((size_t)out_dim * 4);

    for (size_t i = 0; i < s_sz; ++i) h_S[i] = 123 + (i % 3); /* 2^-4 .. 2^-2 */
    /* Pseudo-random non-cancelling weights (realistic neural net distribution) */
    uint64_t st = 0x1214CAFEBABEULL;
    for (size_t i = 0; i < w_sz; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        int v = (int)((st >> 56) & 15) - 8;
        h_W[i] = __nv_fp8_e4m3((float)v * 0.25f);
    }
    for (size_t i = 0; i < (size_t)rank * in_dim; ++i) h_A[i] = __float2bfloat16(sinf((float)i * 0.011f) * 0.05f);
    for (size_t i = 0; i < (size_t)out_dim * rank; ++i) h_B[i] = __float2bfloat16(cosf((float)i * 0.017f) * 0.05f);
    for (int i = 0; i < in_dim; ++i) h_X[i] = sinf((float)i * 0.007f) * 0.5f;

    __nv_fp8_e4m3* d_W; uint8_t* d_S; __nv_bfloat16 *d_A, *d_B;
    float *d_X, *d_H, *d_Y;
    cudaMalloc(&d_W, w_sz); cudaMalloc(&d_S, s_sz);
    cudaMalloc(&d_A, (size_t)rank * in_dim * 2);
    cudaMalloc(&d_B, (size_t)out_dim * rank * 2);
    cudaMalloc(&d_X, (size_t)in_dim * 4);
    cudaMalloc(&d_H, (size_t)rank * 4);
    cudaMalloc(&d_Y, (size_t)out_dim * 4);

    cudaMemcpy(d_W, h_W, w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_S, h_S, s_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, h_A, (size_t)rank * in_dim * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, (size_t)out_dim * rank * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_X, h_X, (size_t)in_dim * 4, cudaMemcpyHostToDevice);

    /* Base FP8 output Y_base = W @ X */
    fp8_ref_gemv_kernel<<<out_dim / 4, 128>>>(d_W, d_S, d_X, d_Y, out_dim, in_dim);
    cudaMemcpy(h_Y_base, d_Y, (size_t)out_dim * 4, cudaMemcpyDeviceToHost);

    /* Exact CPU FP64 golden reference for LoRA delta = scale * B @ (A @ X) */
    double* ref_h = (double*)calloc(rank, sizeof(double));
    for (int q = 0; q < rank; ++q) {
        double s = 0.0;
        for (int k = 0; k < in_dim; ++k) s += (double)__bfloat162float(h_A[(size_t)q * in_dim + k]) * (double)h_X[k];
        ref_h[q] = s;
    }
    double* ref_y = (double*)malloc((size_t)out_dim * sizeof(double));
    for (int r = 0; r < out_dim; ++r) {
        double d = 0.0;
        for (int q = 0; q < rank; ++q) d += (double)__bfloat162float(h_B[(size_t)r * rank + q]) * ref_h[q];
        ref_y[r] = (double)h_Y_base[r] + (double)scale * d;
    }

    /* 1. Mode B: Dynamic Bypass accuracy & 40-layer projected latency */
    ktv_lora_dynamic_a_kernel<<<dim3((rank + 3) / 4, 1), 128>>>(d_X, d_A, d_H, 1, in_dim, rank);
    ktv_lora_dynamic_b_add_kernel<<<dim3((out_dim + 255) / 256, 1), 256>>>(d_H, d_B, d_Y, 1, out_dim, rank, scale);
    cudaMemcpy(h_Y_dyn, d_Y, (size_t)out_dim * 4, cudaMemcpyDeviceToHost);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    /* 40 layers x 2 primary adapters (wo_b + shared.w2) ~ 80 dynamic calls */
    for (int i = 0; i < 80; ++i) {
        ktv_lora_dynamic_a_kernel<<<dim3((rank + 3) / 4, 1), 128>>>(d_X, d_A, d_H, 1, in_dim, rank);
        ktv_lora_dynamic_b_add_kernel<<<dim3((out_dim + 255) / 256, 1), 256>>>(d_H, d_B, d_Y, 1, out_dim, rank, scale);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float dyn_ms = 0.0f;
    cudaEventElapsedTime(&dyn_ms, e0, e1);
    res.dynamic_40l_ms = dyn_ms;

    /* 2. Mode A: Load-Time FP8 [32x32] UE8M0 Merge accuracy & 40-layer merge time */
    dim3 merge_grid(in_dim / 32, out_dim / 32);
    cudaEventRecord(e0);
    ktv_lora_merge_fp8_block32_kernel<<<merge_grid, 256>>>(d_W, d_S, d_A, d_B, out_dim, in_dim, rank, scale);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float mrg_1_ms = 0.0f;
    cudaEventElapsedTime(&mrg_1_ms, e0, e1);
    res.merge_40l_ms = (double)mrg_1_ms * 80.0; /* projected 40L x 2 adapters load-time merge */

    fp8_ref_gemv_kernel<<<out_dim / 4, 128>>>(d_W, d_S, d_X, d_Y, out_dim, in_dim);
    cudaMemcpy(h_Y_mrg, d_Y, (size_t)out_dim * 4, cudaMemcpyDeviceToHost);

    /* Compare both modes vs exact FP64 reference */
    auto score = [&](const float* y, double& cos_out, double& err_out) {
        double dot = 0, na = 0, nb = 0, me = 0;
        for (int r = 0; r < out_dim; ++r) {
            double a = y[r], b = ref_y[r];
            me = fmax(me, fabs(a - b));
            dot += a * b; na += a * a; nb += b * b;
        }
        cos_out = dot / (sqrt(na) * sqrt(nb));
        err_out = me;
    };
    score(h_Y_dyn, res.dynamic_cos, res.dynamic_max_err);
    score(h_Y_mrg, res.merge_cos, res.merge_max_err);
    res.ok = (res.dynamic_cos > 0.999999 && res.merge_cos > 0.995) ? 1 : 0;

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_W); cudaFree(d_S); cudaFree(d_A); cudaFree(d_B);
    cudaFree(d_X); cudaFree(d_H); cudaFree(d_Y);
    free(h_W); free(h_S); free(h_A); free(h_B);
    free(h_X); free(h_Y_base); free(h_Y_dyn); free(h_Y_mrg);
    free(ref_h); free(ref_y);
    return res;
}

} // extern "C"
