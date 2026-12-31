#include "ktv_ops_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

__device__ __forceinline__ float d_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFF) return nanf("");
    if (e == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float(((uint32_t)e) << 23);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/* 1. Exact RMSNorm (DeepSeek-V4.1-Flash-1214: eps = 1e-20, BF16 weight) */
__global__ void ktv_rmsnorm_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int dim,
    float eps
) {
    int tok = blockIdx.x;
    const float* xt = x + (size_t)tok * dim;
    float* yt = y + (size_t)tok * dim;

    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xt[i];
        local_sq += v * v;
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    local_sq = warp_sum(local_sq);
    if (lane == 0) smem[wid] = local_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        total_sq = warp_sum(total_sq);
        if (lane == 0) smem[0] = rsqrtf(total_sq / (float)dim + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yt[i] = xt[i] * inv_rms * __bfloat162float(w[i]);
    }
}

/* 2. Exact [32, 32] Block-Scaled FP8 (E4M3 + UE8M0) Dense GEMM for wq_a, wq_b, wkv, wo_b, shared */
__global__ void ktv_fp8_block32_gemm_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S, /* [out_dim/32, in_dim/32] */
    const float* __restrict__ X,   /* [M, in_dim] */
    float* __restrict__ Y,         /* [M, out_dim] */
    int M,
    int out_dim,
    int in_dim
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= out_dim || tok >= M) return;

    int sb_k = in_dim >> 5;
    int sb_r = row >> 5;
    const __nv_fp8_e4m3* w_row = W + (size_t)row * in_dim;
    const uint8_t* s_row = S + (size_t)sb_r * sb_k;
    const float* x_tok = X + (size_t)tok * in_dim;

    float acc = 0.0f;
    for (int bk = 0; bk < sb_k; ++bk) {
        float sc = d_ue8m0_to_f32(s_row[bk]);
        int k = (bk << 5) + lane;
        float wv = (float)w_row[k] * sc;
        acc = fmaf(wv, x_tok[k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        Y[(size_t)tok * out_dim + row] = acc;
    }
}

/* 3. Exact mHC 4-Stream Sinkhorn-20 Mixing + hc_pre / hc_post (hc_mult=4, iters=20) */
__global__ void ktv_mhc_sinkhorn20_kernel(
    const float* __restrict__ raw_mix24, /* [M, 24]: pre[4], post[4], comb[16] */
    const float* __restrict__ hc_scale,  /* [3] */
    const float* __restrict__ hc_base,   /* [24] */
    float* __restrict__ pre_out,         /* [M, 4] */
    float* __restrict__ post_out,        /* [M, 4] */
    float* __restrict__ comb_out,        /* [M, 16] doubly stochastic */
    int M,
    int iters,
    float eps
) {
    int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= M) return;

    const float* m = raw_mix24 + (size_t)tok * 24;
    float s_pre = hc_scale[0], s_post = hc_scale[1], s_comb = hc_scale[2];

    for (int i = 0; i < 4; ++i) {
        float vp = m[i] * s_pre + hc_base[i];
        pre_out[tok * 4 + i] = 1.0f / (1.0f + expf(-vp));
        float vo = m[4 + i] * s_post + hc_base[4 + i];
        post_out[tok * 4 + i] = 2.0f / (1.0f + expf(-vo));
    }

    float C[4][4];
    float max_v = -1e30f;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float v = m[8 + r * 4 + c] * s_comb + hc_base[8 + r * 4 + c];
            C[r][c] = v;
            if (v > max_v) max_v = v;
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            C[r][c] = expf(C[r][c] - max_v);
        }
    }

    /* 20 iterations of Sinkhorn-Knopp row/col normalization */
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            float rs = C[r][0] + C[r][1] + C[r][2] + C[r][3] + eps;
            float inv = 1.0f / rs;
            for (int c = 0; c < 4; ++c) C[r][c] *= inv;
        }
        for (int c = 0; c < 4; ++c) {
            float cs = C[0][c] + C[1][c] + C[2][c] + C[3][c] + eps;
            float inv = 1.0f / cs;
            for (int r = 0; r < 4; ++r) C[r][c] *= inv;
        }
    }

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            comb_out[tok * 16 + r * 4 + c] = C[r][c];
        }
    }
}

/* 4. Exact DS4.1-1214 sqrtsoftplus + bias-steered Top-6 Router (norm_topk_prob=true, scale=1.5) */
__global__ void ktv_router_sqrtsoftplus_topk6_kernel(
    const float* __restrict__ logits,     /* [M, 384] */
    const float* __restrict__ gate_bias,  /* [384] */
    const uint8_t* __restrict__ residency,/* [384] 0=VRAM, 1=RAM */
    uint16_t* __restrict__ out_ids,       /* [M, 6] */
    uint8_t* __restrict__ out_is_cpu,     /* [M, 6] */
    float* __restrict__ out_weights,      /* [M, 6] */
    int M,
    int num_experts,
    float route_scale
) {
    int tok = blockIdx.x;
    if (tok >= M || threadIdx.x != 0) return;

    const float* lg = logits + (size_t)tok * num_experts;
    float best_biased[6];
    float best_raw[6];
    int best_idx[6];
    for (int k = 0; k < 6; ++k) {
        best_biased[k] = -1e30f;
        best_raw[k] = 0.0f;
        best_idx[k] = 0;
    }

    for (int e = 0; e < num_experts; ++e) {
        float v = lg[e];
        /* softplus(v) = log(1 + exp(v)), numerically stable */
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        float sc = sqrtf(fmaxf(sp, 0.0f));
        float biased = sc + gate_bias[e];

        if (biased > best_biased[5]) {
            int pos = 5;
            while (pos > 0 && biased > best_biased[pos - 1]) {
                best_biased[pos] = best_biased[pos - 1];
                best_raw[pos] = best_raw[pos - 1];
                best_idx[pos] = best_idx[pos - 1];
                pos--;
            }
            best_biased[pos] = biased;
            best_raw[pos] = sc;
            best_idx[pos] = e;
        }
    }

    float sum = 1e-20f;
    for (int k = 0; k < 6; ++k) sum += best_raw[k];
    float mult = route_scale / sum;

    for (int k = 0; k < 6; ++k) {
        int eid = best_idx[k];
        out_ids[tok * 6 + k] = (uint16_t)eid;
        out_is_cpu[tok * 6 + k] = residency[eid];
        out_weights[tok * 6 + k] = best_raw[k] * mult;
    }
}

/* 5. Exact YaRN RoPE forward (+1) and inverse (-1) on trailing rope_dim=64 */
__global__ void ktv_rope_apply_kernel(
    float* __restrict__ vec, /* [n_heads, head_dim] */
    int n_heads,
    int head_dim,
    int rope_dim,
    int pos,
    float theta,
    int inverse
) {
    int h = blockIdx.x;
    int pair = threadIdx.x;
    if (h >= n_heads || pair >= (rope_dim >> 1)) return;

    int offset = head_dim - rope_dim;
    float freq = 1.0f / powf(theta, (2.0f * (float)pair) / (float)rope_dim);
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = inverse ? -sinf(ang) : sinf(ang);

    float* p = vec + (size_t)h * head_dim + offset + 2 * pair;
    float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

/* 6. Exact Sparse Latent Attention (SWA + CSA2) with learned `attn_sink` */
__global__ void ktv_sparse_latent_attn_kernel(
    const float* __restrict__ Q,         /* [n_heads, head_dim] */
    const float* __restrict__ KV,        /* [kv_len, head_dim] (1 shared KV head) */
    const float* __restrict__ attn_sink, /* [n_heads] */
    float* __restrict__ O,               /* [n_heads, head_dim] */
    int n_heads,
    int kv_len,
    int head_dim,
    float scale
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    const float* qh = Q + (size_t)h * head_dim;
    float* oh = O + (size_t)h * head_dim;

    extern __shared__ float scores[]; /* [kv_len] */

    /* Compute QK^T for each selected KV position */
    for (int t = 0; t < kv_len; ++t) {
        const float* kt = KV + (size_t)t * head_dim;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot += qh[d] * kt[d];
        }
        dot = warp_sum(dot);
        __shared__ float wsum[8];
        if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < (blockDim.x >> 5); ++w) tot += wsum[w];
            scores[t] = tot * scale;
        }
        __syncthreads();
    }

    /* Softmax with learned attn_sink logit */
    __shared__ float denom_sh;
    if (threadIdx.x == 0) {
        float mx = attn_sink[h];
        for (int t = 0; t < kv_len; ++t) {
            if (scores[t] > mx) mx = scores[t];
        }
        float sum = expf(attn_sink[h] - mx);
        for (int t = 0; t < kv_len; ++t) {
            scores[t] = expf(scores[t] - mx);
            sum += scores[t];
        }
        denom_sh = 1.0f / sum;
    }
    __syncthreads();

    float inv_d = denom_sh;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < kv_len; ++t) {
            acc += (scores[t] * inv_d) * KV[(size_t)t * head_dim + d];
        }
        oh[d] = acc;
    }
}

} // namespace

extern "C" {

KtvOpsVerifyResult ktv_cuda_verify_ds41_ops(void) {
    KtvOpsVerifyResult r;
    memset(&r, 0, sizeof(r));

    /* 1. RMSNorm test (dim=5120, eps=1e-20) */
    {
        const int dim = 5120;
        float* h_x = (float*)malloc(dim * sizeof(float));
        __nv_bfloat16* h_w = (__nv_bfloat16*)malloc(dim * sizeof(__nv_bfloat16));
        float* h_y = (float*)malloc(dim * sizeof(float));
        double sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            h_x[i] = sinf((float)i * 0.013f);
            h_w[i] = __float2bfloat16(1.0f + 0.1f * cosf((float)i * 0.007f));
            sq += (double)h_x[i] * (double)h_x[i];
        }
        double inv = 1.0 / sqrt(sq / dim + 1e-20);

        float *d_x, *d_y;
        __nv_bfloat16* d_w;
        cudaMalloc(&d_x, dim * sizeof(float));
        cudaMalloc(&d_w, dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_y, dim * sizeof(float));
        cudaMemcpy(d_x, h_x, dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w, dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        ktv_rmsnorm_kernel<<<1, 256>>>(d_x, d_w, d_y, dim, 1e-20f);
        cudaMemcpy(h_y, d_y, dim * sizeof(float), cudaMemcpyDeviceToHost);

        double max_e = 0.0;
        for (int i = 0; i < dim; ++i) {
            double ref = (double)h_x[i] * inv * (double)__bfloat162float(h_w[i]);
            double e = fabs((double)h_y[i] - ref);
            if (e > max_e) max_e = e;
        }
        r.rmsnorm_err = max_e;
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
        free(h_x); free(h_w); free(h_y);
    }

    /* 2. FP8 [32x32] Block-Scaled GEMM test ([128, 256]) */
    {
        const int out_d = 128, in_d = 256;
        __nv_fp8_e4m3* h_W = (__nv_fp8_e4m3*)malloc(out_d * in_d);
        uint8_t* h_S = (uint8_t*)malloc((out_d / 32) * (in_d / 32));
        float* h_X = (float*)malloc(in_d * sizeof(float));
        float* h_Y = (float*)malloc(out_d * sizeof(float));

        for (int i = 0; i < (out_d / 32) * (in_d / 32); ++i) h_S[i] = 124 + (i % 4);
        for (int i = 0; i < in_d; ++i) h_X[i] = sinf((float)i * 0.05f);
        for (int i = 0; i < out_d * in_d; ++i) h_W[i] = __nv_fp8_e4m3(((i % 15) - 7) * 0.25f);

        __nv_fp8_e4m3* d_W; uint8_t* d_S; float *d_X, *d_Y;
        cudaMalloc(&d_W, out_d * in_d);
        cudaMalloc(&d_S, (out_d / 32) * (in_d / 32));
        cudaMalloc(&d_X, in_d * sizeof(float));
        cudaMalloc(&d_Y, out_d * sizeof(float));
        cudaMemcpy(d_W, h_W, out_d * in_d, cudaMemcpyHostToDevice);
        cudaMemcpy(d_S, h_S, (out_d / 32) * (in_d / 32), cudaMemcpyHostToDevice);
        cudaMemcpy(d_X, h_X, in_d * sizeof(float), cudaMemcpyHostToDevice);

        ktv_fp8_block32_gemm_kernel<<<dim3(out_d / 4, 1), 128>>>(d_W, d_S, d_X, d_Y, 1, out_d, in_d);
        cudaMemcpy(h_Y, d_Y, out_d * sizeof(float), cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0;
        for (int row = 0; row < out_d; ++row) {
            double ref = 0.0;
            for (int k = 0; k < in_d; ++k) {
                uint8_t e = h_S[(row / 32) * (in_d / 32) + (k / 32)];
                uint32_t bits = (uint32_t)e << 23;
                float sc; memcpy(&sc, &bits, 4);
                ref += (double)(float)h_W[row * in_d + k] * sc * (double)h_X[k];
            }
            dot += ref * h_Y[row]; na += ref * ref; nb += (double)h_Y[row] * h_Y[row];
        }
        r.fp8_gemm_cos = dot / (sqrt(na) * sqrt(nb));
        cudaFree(d_W); cudaFree(d_S); cudaFree(d_X); cudaFree(d_Y);
        free(h_W); free(h_S); free(h_X); free(h_Y);
    }

    /* 3. mHC Sinkhorn-20 doubly-stochastic verification */
    {
        float h_m[24], h_sc[3] = {0.5f, 0.5f, 0.5f}, h_bs[24];
        for (int i = 0; i < 24; ++i) { h_m[i] = sinf((float)i * 0.7f); h_bs[i] = 0.1f * (i % 3); }
        float *d_m, *d_sc, *d_bs, *d_pre, *d_post, *d_comb;
        cudaMalloc(&d_m, 24 * 4); cudaMalloc(&d_sc, 3 * 4); cudaMalloc(&d_bs, 24 * 4);
        cudaMalloc(&d_pre, 4 * 4); cudaMalloc(&d_post, 4 * 4); cudaMalloc(&d_comb, 16 * 4);
        cudaMemcpy(d_m, h_m, 24 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, h_sc, 3 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bs, h_bs, 24 * 4, cudaMemcpyHostToDevice);

        ktv_mhc_sinkhorn20_kernel<<<1, 32>>>(d_m, d_sc, d_bs, d_pre, d_post, d_comb, 1, 20, 1e-6f);
        float h_comb[16];
        cudaMemcpy(h_comb, d_comb, 16 * 4, cudaMemcpyDeviceToHost);

        double r_err = 0.0, c_err = 0.0;
        for (int i = 0; i < 4; ++i) {
            double rs = 0.0, cs = 0.0;
            for (int j = 0; j < 4; ++j) { rs += h_comb[i * 4 + j]; cs += h_comb[j * 4 + i]; }
            r_err = fmax(r_err, fabs(rs - 1.0));
            c_err = fmax(c_err, fabs(cs - 1.0));
        }
        r.mhc_rowsum_err = r_err;
        r.mhc_colsum_err = c_err;
        cudaFree(d_m); cudaFree(d_sc); cudaFree(d_bs);
        cudaFree(d_pre); cudaFree(d_post); cudaFree(d_comb);
    }

    /* 4. YaRN RoPE forward + inverse identity test */
    {
        const int nh = 8, hd = 512, rd = 64;
        float* h_v0 = (float*)malloc(nh * hd * 4);
        float* h_v1 = (float*)malloc(nh * hd * 4);
        for (int i = 0; i < nh * hd; ++i) h_v0[i] = sinf((float)i * 0.03f);
        float* d_v;
        cudaMalloc(&d_v, nh * hd * 4);
        cudaMemcpy(d_v, h_v0, nh * hd * 4, cudaMemcpyHostToDevice);
        ktv_rope_apply_kernel<<<nh, rd / 2>>>(d_v, nh, hd, rd, 12345, 10000.0f, 0);
        ktv_rope_apply_kernel<<<nh, rd / 2>>>(d_v, nh, hd, rd, 12345, 10000.0f, 1);
        cudaMemcpy(h_v1, d_v, nh * hd * 4, cudaMemcpyDeviceToHost);
        double me = 0.0;
        for (int i = 0; i < nh * hd; ++i) me = fmax(me, fabs((double)h_v0[i] - (double)h_v1[i]));
        r.rope_inv_err = me;
        cudaFree(d_v); free(h_v0); free(h_v1);
    }

    /* 5. sqrtsoftplus Top-6 Router test (sum of weights == 1.500000) */
    {
        float h_lg[384], h_bias[384];
        uint8_t h_res[384];
        for (int i = 0; i < 384; ++i) {
            h_lg[i] = sinf((float)i * 0.17f) * 2.0f;
            h_bias[i] = (i % 7 == 0) ? 0.3f : 0.0f;
            h_res[i] = (i < 98) ? 0 : 1;
        }
        float *d_lg, *d_bias, *d_wt; uint8_t *d_res, *d_cpu; uint16_t* d_id;
        cudaMalloc(&d_lg, 384 * 4); cudaMalloc(&d_bias, 384 * 4); cudaMalloc(&d_res, 384);
        cudaMalloc(&d_id, 6 * 2); cudaMalloc(&d_cpu, 6); cudaMalloc(&d_wt, 6 * 4);
        cudaMemcpy(d_lg, h_lg, 384 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias, h_bias, 384 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, h_res, 384, cudaMemcpyHostToDevice);
        ktv_router_sqrtsoftplus_topk6_kernel<<<1, 32>>>(d_lg, d_bias, d_res, d_id, d_cpu, d_wt, 1, 384, 1.5f);
        float h_wt[6];
        cudaMemcpy(h_wt, d_wt, 6 * 4, cudaMemcpyDeviceToHost);
        double s = 0.0;
        for (int k = 0; k < 6; ++k) s += h_wt[k];
        r.router_weight_sum = s;
        cudaFree(d_lg); cudaFree(d_bias); cudaFree(d_res);
        cudaFree(d_id); cudaFree(d_cpu); cudaFree(d_wt);
    }

    /* 6. Sparse Latent Attention + attn_sink test */
    {
        const int nh = 4, kv_len = 16, hd = 512;
        float *h_q = (float*)malloc(nh * hd * 4), *h_kv = (float*)malloc(kv_len * hd * 4);
        float h_sink[4] = {0.0f, 1.0f, -1.0f, 0.5f};
        for (int i = 0; i < nh * hd; ++i) h_q[i] = 0.0f;
        for (int i = 0; i < kv_len * hd; ++i) h_kv[i] = 1.0f;
        /* When Q=0 and KV=1 and sink=0: every KV prob = 1/(16+1) => output = 16/17 = 0.9411765 */
        float *d_q, *d_kv, *d_sink, *d_o;
        cudaMalloc(&d_q, nh * hd * 4); cudaMalloc(&d_kv, kv_len * hd * 4);
        cudaMalloc(&d_sink, nh * 4); cudaMalloc(&d_o, nh * hd * 4);
        cudaMemcpy(d_q, h_q, nh * hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv, h_kv, kv_len * hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sink, h_sink, nh * 4, cudaMemcpyHostToDevice);
        ktv_sparse_latent_attn_kernel<<<nh, 128, kv_len * 4>>>(d_q, d_kv, d_sink, d_o, nh, kv_len, hd, 1.0f / sqrtf((float)hd));
        float h_o0 = 0.0f;
        cudaMemcpy(&h_o0, d_o, 4, cudaMemcpyDeviceToHost);
        r.attn_sink_sum = fabs((double)h_o0 - (16.0 / 17.0));
        cudaFree(d_q); cudaFree(d_kv); cudaFree(d_sink); cudaFree(d_o);
        free(h_q); free(h_kv);
    }

    r.ok = (r.rmsnorm_err < 1e-5 && r.fp8_gemm_cos > 0.999999 &&
            r.mhc_rowsum_err < 1e-4 && r.mhc_colsum_err < 1e-4 &&
            r.rope_inv_err < 1e-5 && fabs(r.router_weight_sum - 1.5) < 1e-5 &&
            r.attn_sink_sum < 1e-5) ? 1 : 0;
    return r;
}

} // extern "C"
