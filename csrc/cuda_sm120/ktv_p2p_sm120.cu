#include "ktv_p2p_sm120.hpp"
#include "ktv_pdl.cuh"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

__device__ __forceinline__ void sys_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t sys_load_acquire_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void p2p_barrier_pair(
    uint32_t* my_flag,
    uint32_t* peer_flag,
    uint32_t epoch
) {
    __threadfence_system();
    sys_store_release_u32(peer_flag, epoch);
    while (sys_load_acquire_u32(my_flag) < epoch) {
        /* spin on local VRAM flag written directly via peer BAR1 */
    }
}

/*
 * Fast 1-CTA Direct BAR1 AllReduce for small payloads (<= 32 KiB, B=1..8 decode):
 * Vectorized float4 copy to peer BAR1 staging slot, system-scope epoch doorbell,
 * direct reduction in-place. 100% CUDA-Graph capturable.
 */
__global__ void ktv_p2p_ar_small_kernel(
    float* __restrict__ inout,
    float* __restrict__ my_slot,
    float* __restrict__ peer_slot,
    uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    size_t count,
    uint32_t epoch
) {
    ktv_pdl_wait();
    size_t n4 = count >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(inout);
    float4* dst_peer4 = reinterpret_cast<float4*>(peer_slot);
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst_peer4[i] = src4[i];
    }
    for (size_t i = (n4 << 2) + threadIdx.x; i < count; i += blockDim.x) {
        peer_slot[i] = inout[i];
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        p2p_barrier_pair(my_flag, peer_flag, epoch);
    }
    __syncthreads();

    float4* io4 = reinterpret_cast<float4*>(inout);
    const float4* rx4 = reinterpret_cast<const float4*>(my_slot);
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 a = io4[i];
        float4 b = rx4[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        io4[i] = a;
    }
    for (size_t i = (n4 << 2) + threadIdx.x; i < count; i += blockDim.x) {
        inout[i] += my_slot[i];
    }
    ktv_pdl_trigger();
}

/*
 * Multi-CTA Pairwise Recursive-Doubling AllReduce (> 32 KiB):
 * Strictly 1-to-1 per hop across PCIe 5.0 switches/root ports so posted writes
 * never trigger PCIe Root Port credit starvation.
 */
__global__ void ktv_p2p_ar_pairwise_push_kernel(
    const float* __restrict__ inout,
    float* __restrict__ peer_slot,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ my_arrive_counter,
    size_t count,
    uint32_t epoch,
    int total_ctas
) {
    ktv_pdl_wait();
    size_t n4 = count >> 2;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const float4* src4 = reinterpret_cast<const float4*>(inout);
    float4* dst4 = reinterpret_cast<float4*>(peer_slot);
    for (size_t i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    for (size_t i = (n4 << 2) + tid; i < count; i += stride) {
        peer_slot[i] = inout[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t done = atomicAdd(my_arrive_counter, 1u) + 1u;
        if (done == (uint32_t)total_ctas) {
            *my_arrive_counter = 0u;
            sys_store_release_u32(peer_flag, epoch);
        }
    }
}

__global__ void ktv_p2p_ar_pairwise_reduce_kernel(
    float* __restrict__ inout,
    const float* __restrict__ my_slot,
    const uint32_t* __restrict__ my_flag,
    size_t count,
    uint32_t epoch
) {
    if (threadIdx.x == 0) {
        while (sys_load_acquire_u32(my_flag) < epoch) {}
    }
    __syncthreads();
    size_t n4 = count >> 2;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4* io4 = reinterpret_cast<float4*>(inout);
    const float4* rx4 = reinterpret_cast<const float4*>(my_slot);
    for (size_t i = tid; i < n4; i += stride) {
        float4 a = io4[i];
        float4 b = rx4[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        io4[i] = a;
    }
    for (size_t i = (n4 << 2) + tid; i < count; i += stride) {
        inout[i] += my_slot[i];
    }
    ktv_pdl_trigger();
}

/*
 * 40-Byte Sharded Argmax P2P Kernel:
 * Each rank reduces its local vocab shard in 1 CTA and exchanges only 8 bytes
 * (float val + int32 global_idx) over BAR1 P2P instead of gathering MBs of logits.
 */
__global__ void ktv_p2p_sharded_argmax_kernel(
    const float* __restrict__ local_logits,
    int local_vocab,
    int vocab_offset,
    KtvP2pArgmaxSlot* __restrict__ my_slot,
    KtvP2pArgmaxSlot* __restrict__ peer_slot,
    uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    int32_t* __restrict__ out_best_idx,
    uint32_t epoch
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    float best_v = -1e38f;
    int32_t best_i = vocab_offset;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        float v = local_logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = vocab_offset + i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = s_val[threadIdx.x + s];
            int32_t oi = s_idx[threadIdx.x + s];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        peer_slot->val = s_val[0];
        peer_slot->idx = s_idx[0];
        p2p_barrier_pair(my_flag, peer_flag, epoch);
        float pv = my_slot->val;
        int32_t pi = my_slot->idx;
        int32_t win = (pv > s_val[0] || (pv == s_val[0] && pi < s_idx[0])) ? pi : s_idx[0];
        *out_best_idx = win;
    }
}

} // namespace

extern "C" {

int ktv_p2p_init(KtvP2pContext* ctx, const int* devices, int world_size, size_t max_bytes) {
    if (!ctx || !devices || world_size < 2 || world_size > KTV_P2P_MAX_RANKS) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->world_size = world_size;
    ctx->slot_bytes = max_bytes;
    ctx->epoch = 0;

    for (int r = 0; r < world_size; ++r) {
        ctx->devices[r] = devices[r];
        if (cudaSetDevice(devices[r]) != cudaSuccess) return -1;
        for (int s = 0; s < KTV_P2P_SLOTS; ++s) {
            if (cudaMalloc(&ctx->peer_buf[r][s], max_bytes) != cudaSuccess) return -1;
            if (cudaMalloc(&ctx->peer_argmax[r][s], sizeof(KtvP2pArgmaxSlot)) != cudaSuccess) return -1;
        }
        /* [0..KTV_P2P_SLOTS-1]: peer arrival flags, [KTV_P2P_SLOTS]: local CTA arrive counter */
        if (cudaMalloc(&ctx->peer_flags[r], 8 * sizeof(uint32_t)) != cudaSuccess) return -1;
        cudaMemset(ctx->peer_flags[r], 0, 8 * sizeof(uint32_t));
    }

    for (int i = 0; i < world_size; ++i) {
        cudaSetDevice(devices[i]);
        for (int j = 0; j < world_size; ++j) {
            if (i == j) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, devices[i], devices[j]);
            if (!can) {
                fprintf(stderr, "[ktv_p2p] P2P not available %d -> %d\n", devices[i], devices[j]);
                return -1;
            }
            cudaError_t err = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                fprintf(stderr, "[ktv_p2p] EnablePeerAccess %d -> %d failed: %s\n",
                        devices[i], devices[j], cudaGetErrorString(err));
                return -1;
            }
            cudaGetLastError();
        }
    }
    return 0;
}

void ktv_p2p_destroy(KtvP2pContext* ctx) {
    if (!ctx) return;
    for (int r = 0; r < ctx->world_size; ++r) {
        cudaSetDevice(ctx->devices[r]);
        for (int s = 0; s < KTV_P2P_SLOTS; ++s) {
            if (ctx->peer_buf[r][s]) cudaFree(ctx->peer_buf[r][s]);
            if (ctx->peer_argmax[r][s]) cudaFree(ctx->peer_argmax[r][s]);
        }
        if (ctx->peer_flags[r]) cudaFree(ctx->peer_flags[r]);
    }
    memset(ctx, 0, sizeof(*ctx));
}

int ktv_p2p_allreduce_f32(
    KtvP2pContext* ctx,
    float* const* d_ptrs,
    size_t count,
    cudaStream_t* streams
) {
    if (!ctx || ctx->world_size != 2 || count * sizeof(float) > ctx->slot_bytes) return -1;
    uint32_t ep = ++ctx->epoch;
    int slot = (int)(ep & 1u);
    size_t bytes = count * sizeof(float);

    if (bytes <= 32768) {
        for (int r = 0; r < 2; ++r) {
            int peer = r ^ 1;
            cudaSetDevice(ctx->devices[r]);
            ktv_launch_pdl(
                ktv_p2p_ar_small_kernel,
                dim3(1), dim3(256), 0, streams[r],
                d_ptrs[r],
                (float*)ctx->peer_buf[r][slot],
                (float*)ctx->peer_buf[peer][slot],
                &ctx->peer_flags[r][slot],
                &ctx->peer_flags[peer][slot],
                count, ep
            );
        }
    } else {
        int ctas = (int)((count + 1023) / 1024);
        if (ctas > 64) ctas = 64;
        for (int r = 0; r < 2; ++r) {
            int peer = r ^ 1;
            cudaSetDevice(ctx->devices[r]);
            ktv_launch_pdl(
                ktv_p2p_ar_pairwise_push_kernel,
                dim3(ctas), dim3(256), 0, streams[r],
                d_ptrs[r],
                (float*)ctx->peer_buf[peer][slot],
                &ctx->peer_flags[peer][slot],
                &ctx->peer_flags[r][2 + slot],
                count, ep, ctas
            );
            ktv_launch_pdl(
                ktv_p2p_ar_pairwise_reduce_kernel,
                dim3(ctas), dim3(256), 0, streams[r],
                d_ptrs[r],
                (const float*)ctx->peer_buf[r][slot],
                &ctx->peer_flags[r][slot],
                count, ep
            );
        }
    }
    return 0;
}

int ktv_p2p_sharded_argmax_f32(
    KtvP2pContext* ctx,
    const float* const* d_local_logits,
    int local_vocab,
    int32_t* const* d_global_best_idx,
    cudaStream_t* streams
) {
    if (!ctx || ctx->world_size != 2) return -1;
    uint32_t ep = ++ctx->epoch;
    int slot = (int)(ep & 1u);
    for (int r = 0; r < 2; ++r) {
        int peer = r ^ 1;
        cudaSetDevice(ctx->devices[r]);
        ktv_p2p_sharded_argmax_kernel<<<1, 256, 0, streams[r]>>>(
            d_local_logits[r], local_vocab, r * local_vocab,
            ctx->peer_argmax[r][slot], ctx->peer_argmax[peer][slot],
            &ctx->peer_flags[r][4 + slot], &ctx->peer_flags[peer][4 + slot],
            d_global_best_idx[r], ep
        );
    }
    return 0;
}

KtvP2pBenchResult ktv_p2p_verify_and_bench(int world_size) {
    KtvP2pBenchResult res;
    memset(&res, 0, sizeof(res));
    res.world_size = world_size;
    if (world_size != 2) return res;

    int devs[2] = {0, 1};
    const size_t max_count = 65536; /* 256 KiB FP32 */
    KtvP2pContext ctx;
    if (ktv_p2p_init(&ctx, devs, 2, max_count * sizeof(float)) != 0) return res;

    cudaStream_t streams[2];
    float* d_buf[2];
    float* d_logits[2];
    int32_t* d_best[2];
    const int local_vocab = 64640; /* 129,280 / 2 */

    float* h0 = (float*)malloc(max_count * sizeof(float));
    float* h1 = (float*)malloc(max_count * sizeof(float));
    float* h_out = (float*)malloc(max_count * sizeof(float));
    for (size_t i = 0; i < max_count; ++i) {
        h0[i] = (float)((int)(i % 97) - 48) * 0.25f;
        h1[i] = (float)((int)(i % 53) - 26) * 0.50f;
    }

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaStreamCreate(&streams[r]);
        cudaMalloc(&d_buf[r], max_count * sizeof(float));
        cudaMalloc(&d_logits[r], (size_t)local_vocab * sizeof(float));
        cudaMalloc(&d_best[r], sizeof(int32_t));
        cudaMemcpy(d_buf[r], r == 0 ? h0 : h1, max_count * sizeof(float), cudaMemcpyHostToDevice);
    }

    /* 1. Bit-exact accuracy test (both 16 KiB small path & 256 KiB pairwise path) */
    ktv_p2p_allreduce_f32(&ctx, d_buf, 4096, streams);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    cudaSetDevice(0);
    cudaMemcpy(h_out, d_buf[0], 4096 * sizeof(float), cudaMemcpyDeviceToHost);
    double max_err = 0.0;
    for (size_t i = 0; i < 4096; ++i) {
        double e = fabs((double)h_out[i] - (double)(h0[i] + h1[i]));
        if (e > max_err) max_err = e;
    }

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaMemcpy(d_buf[r], r == 0 ? h0 : h1, max_count * sizeof(float), cudaMemcpyHostToDevice);
    }
    ktv_p2p_allreduce_f32(&ctx, d_buf, max_count, streams);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    cudaSetDevice(1);
    cudaMemcpy(h_out, d_buf[1], max_count * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < max_count; ++i) {
        double e = fabs((double)h_out[i] - (double)(h0[i] + h1[i]));
        if (e > max_err) max_err = e;
    }
    res.max_abs_err = max_err;

    /* 2. Sharded Argmax exactness test (129,280 vocab across 2 GPUs) */
    float* hl0 = (float*)calloc((size_t)local_vocab, sizeof(float));
    float* hl1 = (float*)calloc((size_t)local_vocab, sizeof(float));
    hl0[12345] = 9.5f;
    hl1[54321] = 17.25f; /* Global winner = 64640 + 54321 = 118961 */
    cudaSetDevice(0); cudaMemcpy(d_logits[0], hl0, (size_t)local_vocab * sizeof(float), cudaMemcpyHostToDevice);
    cudaSetDevice(1); cudaMemcpy(d_logits[1], hl1, (size_t)local_vocab * sizeof(float), cudaMemcpyHostToDevice);
    ktv_p2p_sharded_argmax_f32(&ctx, (const float* const*)d_logits, local_vocab, d_best, streams);
    int32_t win0 = -1, win1 = -1;
    cudaSetDevice(0); cudaStreamSynchronize(streams[0]); cudaMemcpy(&win0, d_best[0], 4, cudaMemcpyDeviceToHost);
    cudaSetDevice(1); cudaStreamSynchronize(streams[1]); cudaMemcpy(&win1, d_best[1], 4, cudaMemcpyDeviceToHost);
    res.argmax_exact = (win0 == 118961 && win1 == 118961) ? 1 : 0;

    /* 3. Verify CUDA Graph capturability on both ranks (capture per-device with Relaxed mode) */
    cudaGraph_t g[2];
    cudaGraphExec_t ge[2];
    int gok = 1;
    uint32_t g_ep = ++ctx.epoch;
    int g_slot = (int)(g_ep & 1u);
    for (int r = 0; r < 2; ++r) {
        int peer = r ^ 1;
        cudaSetDevice(r);
        if (cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeRelaxed) != cudaSuccess) gok = 0;
        if (gok) {
            ktv_launch_pdl(
                ktv_p2p_ar_small_kernel,
                dim3(1), dim3(256), 0, streams[r],
                d_buf[r],
                (float*)ctx.peer_buf[r][g_slot],
                (float*)ctx.peer_buf[peer][g_slot],
                &ctx.peer_flags[r][g_slot],
                &ctx.peer_flags[peer][g_slot],
                (size_t)4096, g_ep
            );
        }
        if (cudaStreamEndCapture(streams[r], &g[r]) != cudaSuccess) gok = 0;
        if (gok && cudaGraphInstantiate(&ge[r], g[r], 0) != cudaSuccess) gok = 0;
    }
    res.graph_ok = gok;
    if (gok) {
        for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaGraphLaunch(ge[r], streams[r]); }
        for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); cudaGraphExecDestroy(ge[r]); cudaGraphDestroy(g[r]); }
    }

    /* 4. Latency & Bandwidth Microbenchmarks (200 iterations each) */
    cudaSetDevice(0);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    const int ITERS = 200;
    for (int i = 0; i < 20; ++i) ktv_p2p_allreduce_f32(&ctx, d_buf, 4096, streams);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    cudaSetDevice(0); cudaEventRecord(e0, streams[0]);
    for (int i = 0; i < ITERS; ++i) ktv_p2p_allreduce_f32(&ctx, d_buf, 4096, streams);
    cudaSetDevice(0); cudaEventRecord(e1, streams[0]);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    float ms16 = 0.0f; cudaEventElapsedTime(&ms16, e0, e1);
    res.ar_16k_us = (ms16 * 1000.0) / ITERS;

    for (int i = 0; i < 20; ++i) ktv_p2p_allreduce_f32(&ctx, d_buf, max_count, streams);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    cudaSetDevice(0); cudaEventRecord(e0, streams[0]);
    for (int i = 0; i < ITERS; ++i) ktv_p2p_allreduce_f32(&ctx, d_buf, max_count, streams);
    cudaSetDevice(0); cudaEventRecord(e1, streams[0]);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    float ms256 = 0.0f; cudaEventElapsedTime(&ms256, e0, e1);
    res.ar_256k_us = (ms256 * 1000.0) / ITERS;
    res.ar_256k_gbps = ((double)(max_count * sizeof(float)) / 1e9) / (res.ar_256k_us * 1e-6);

    for (int i = 0; i < 20; ++i) ktv_p2p_sharded_argmax_f32(&ctx, (const float* const*)d_logits, local_vocab, d_best, streams);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    cudaSetDevice(0); cudaEventRecord(e0, streams[0]);
    for (int i = 0; i < ITERS; ++i) ktv_p2p_sharded_argmax_f32(&ctx, (const float* const*)d_logits, local_vocab, d_best, streams);
    cudaSetDevice(0); cudaEventRecord(e1, streams[0]);
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
    float ms_am = 0.0f; cudaEventElapsedTime(&ms_am, e0, e1);
    res.argmax_us = (ms_am * 1000.0) / ITERS;

    res.ok = (res.max_abs_err == 0.0 && res.argmax_exact && res.graph_ok) ? 1 : 0;

    cudaSetDevice(0); cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaFree(d_buf[r]); cudaFree(d_logits[r]); cudaFree(d_best[r]);
        cudaStreamDestroy(streams[r]);
    }
    free(h0); free(h1); free(h_out); free(hl0); free(hl1);
    ktv_p2p_destroy(&ctx);
    return res;
}

} // extern "C"
