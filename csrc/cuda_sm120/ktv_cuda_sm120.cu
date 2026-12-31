#include "ktv_cuda_sm120.hpp"
#include "ktv_pdl.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[ktv_cuda] %s failed: %s\n", #call,                \
                    cudaGetErrorString(_e));                                    \
            return -1;                                                          \
        }                                                                       \
    } while (0)

namespace {

__device__ __constant__ float D_E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0xFF) return nanf("");
    if (e == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float(((uint32_t)e) << 23);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float dot8_fp4_f4(uint32_t packed8, float scale, float4 x0, float4 x1) {
    float s = D_E2M1_LUT[(packed8 >>  0) & 0xFu] * x0.x
            + D_E2M1_LUT[(packed8 >>  4) & 0xFu] * x0.y
            + D_E2M1_LUT[(packed8 >>  8) & 0xFu] * x0.z
            + D_E2M1_LUT[(packed8 >> 12) & 0xFu] * x0.w
            + D_E2M1_LUT[(packed8 >> 16) & 0xFu] * x1.x
            + D_E2M1_LUT[(packed8 >> 20) & 0xFu] * x1.y
            + D_E2M1_LUT[(packed8 >> 24) & 0xFu] * x1.z
            + D_E2M1_LUT[(packed8 >> 28) & 0xFu] * x1.w;
    return s * scale;
}

struct DevExpertDesc {
    const uint8_t* gw;
    const uint8_t* gs;
    const uint8_t* uw;
    const uint8_t* us;
    const uint8_t* dw;
    const uint8_t* ds;
    int count;
    int tok_idx[KTV_MAX_SPEC_TOKENS];
    float weights[KTV_MAX_SPEC_TOKENS];
};

/*
 * CUDA Graph Kernel 1: Copy hidden_in to Pinned GraphMailbox and ring system-scope
 * atomic doorbell (`st.release.sys.global.u64`) to wake 9950X3D AVX-512 workers in <1us.
 */
__global__ void ktv_mailbox_dispatch_kernel(
    KtvGraphMailbox* __restrict__ mbox,
    const float* __restrict__ d_hidden_in,
    int n_tokens,
    int hidden_size
) {
    int total = n_tokens * hidden_size;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int idx = tid; idx < total; idx += stride) {
        int t = idx / hidden_size;
        int h = idx - t * hidden_size;
        mbox->hidden_in[t][h] = d_hidden_in[idx];
    }

    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        uint64_t next_seq = mbox->seq_gpu + 1ULL;
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :
                     : "l"(&mbox->seq_gpu), "l"(next_seq)
                     : "memory");
    }
}

/*
 * M2 Batched Coalesced SM120 Gate+Up+SiLU Kernel:
 * - Launches ALL active GPU hot experts concurrently in ONE grid (`grid.y = n_groups`).
 * - Each warp loads 32 x uint32_t = 128 contiguous bytes (256 weights = 8 MXFP4 blocks)
 *   per memory transaction (100% GDDR7 cacheline coalesced, 8x fewer iterations than M1).
 * - Vectorized `float4` activation loads shared across both Gate and Up projections.
 */
__global__ void ktv_gpu_mxfp4_gate_up_silu_batched_kernel(
    const DevExpertDesc* __restrict__ descs,
    const float* __restrict__ d_hidden_in,
    float* __restrict__ d_inter_all, /* [n_groups, KTV_MAX_SPEC_TOKENS, inter_size] */
    int hidden_size,
    int inter_size
) {
    int g = blockIdx.y;
    const DevExpertDesc desc = descs[g];
    int m_tokens = desc.count;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= inter_size) return;
    ktv_pdl_wait();

    int n_u32 = hidden_size >> 3; /* 8 weights per uint32_t */
    int n_blocks = hidden_size >> 5;
    const uint32_t* gw_row = reinterpret_cast<const uint32_t*>(desc.gw + (size_t)row * (hidden_size >> 1));
    const uint8_t*  gs_row = desc.gs + (size_t)row * n_blocks;
    const uint32_t* uw_row = reinterpret_cast<const uint32_t*>(desc.uw + (size_t)row * (hidden_size >> 1));
    const uint8_t*  us_row = desc.us + (size_t)row * n_blocks;

    float g_acc[KTV_MAX_SPEC_TOKENS];
    float u_acc[KTV_MAX_SPEC_TOKENS];
    #pragma unroll
    for (int t = 0; t < KTV_MAX_SPEC_TOKENS; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

    for (int w = lane; w < n_u32; w += 32) {
        int blk = w >> 2; /* 4 uint32_t = 32 weights = 1 MXFP4 block */
        float gs = d_e8m0_to_f32(gs_row[blk]);
        float us = d_e8m0_to_f32(us_row[blk]);
        uint32_t gw8 = __ldg(&gw_row[w]);
        uint32_t uw8 = __ldg(&uw_row[w]);
        int k0 = w << 3;

        for (int t = 0; t < m_tokens; ++t) {
            const float* xp = d_hidden_in + (size_t)desc.tok_idx[t] * hidden_size + k0;
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            g_acc[t] += dot8_fp4_f4(gw8, gs, x0, x1);
            u_acc[t] += dot8_fp4_f4(uw8, us, x0, x1);
        }
    }

    float* inter_g = d_inter_all + (size_t)g * KTV_MAX_SPEC_TOKENS * inter_size;
    for (int t = 0; t < m_tokens; ++t) {
        float gv = warp_reduce_sum(g_acc[t]);
        float uv = warp_reduce_sum(u_acc[t]);
        if (lane == 0) {
            /* Official DS4.1-1214 swiglu_limit = 10.0: clamp gate above, up both sides */
            gv = fminf(gv, 10.0f);
            uv = fminf(fmaxf(uv, -10.0f), 10.0f);
            float silu = gv / (1.0f + expf(-gv));
            inter_g[(size_t)t * inter_size + row] = silu * uv;
        }
    }
    ktv_pdl_trigger();
}

/*
 * M2 Batched Coalesced SM120 Down+AtomicAdd Kernel:
 * Launches all active GPU hot experts concurrently (`grid.y = n_groups`) with
 * hardware-native SM120 L2 float `atomicAdd` for race-free multi-expert accumulation.
 */
__global__ void ktv_gpu_mxfp4_down_add_batched_kernel(
    const DevExpertDesc* __restrict__ descs,
    const float* __restrict__ d_inter_all,
    float* __restrict__ d_gpu_out,
    int hidden_size,
    int inter_size
) {
    int g = blockIdx.y;
    const DevExpertDesc desc = descs[g];
    int m_tokens = desc.count;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= hidden_size) return;
    ktv_pdl_wait();

    int n_u32 = inter_size >> 3;
    int n_blocks = inter_size >> 5;
    const uint32_t* dw_row = reinterpret_cast<const uint32_t*>(desc.dw + (size_t)row * (inter_size >> 1));
    const uint8_t*  ds_row = desc.ds + (size_t)row * n_blocks;
    const float* inter_g = d_inter_all + (size_t)g * KTV_MAX_SPEC_TOKENS * inter_size;

    float d_acc[KTV_MAX_SPEC_TOKENS];
    #pragma unroll
    for (int t = 0; t < KTV_MAX_SPEC_TOKENS; ++t) d_acc[t] = 0.0f;

    for (int w = lane; w < n_u32; w += 32) {
        int blk = w >> 2;
        float ds = d_e8m0_to_f32(ds_row[blk]);
        uint32_t dw8 = __ldg(&dw_row[w]);
        int k0 = w << 3;

        for (int t = 0; t < m_tokens; ++t) {
            const float* ip = inter_g + (size_t)t * inter_size + k0;
            float4 i0 = *reinterpret_cast<const float4*>(ip);
            float4 i1 = *reinterpret_cast<const float4*>(ip + 4);
            d_acc[t] += dot8_fp4_f4(dw8, ds, i0, i1);
        }
    }

    for (int t = 0; t < m_tokens; ++t) {
        float dv = warp_reduce_sum(d_acc[t]);
        if (lane == 0) {
            atomicAdd(&d_gpu_out[(size_t)desc.tok_idx[t] * hidden_size + row], desc.weights[t] * dv);
        }
    }
    ktv_pdl_trigger();
}

/*
 * CUDA Graph Kernel 3: Spin on system-scope acquire load until CPU cold-expert workers
 * commit `seq_cpu >= target_seq`, then fuse `d_gpu_out + mbox->hidden_out`.
 */
__global__ void ktv_mailbox_merge_kernel(
    const KtvGraphMailbox* __restrict__ mbox,
    float* __restrict__ d_gpu_out,
    int n_tokens,
    int hidden_size
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint64_t target = mbox->seq_gpu;
        uint64_t cur = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(cur)
                         : "l"(&mbox->seq_cpu)
                         : "memory");
        } while (cur < target);
        __threadfence_system();
    }
    __syncthreads();

    int total = n_tokens * hidden_size;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int t = idx / hidden_size;
        int h = idx - t * hidden_size;
        d_gpu_out[idx] += mbox->hidden_out[t][h];
    }
}

__global__ void vram_copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void prefill_touch_kernel(const uint4* __restrict__ buf, uint32_t* __restrict__ sink, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n; i += stride) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (idx == 0) sink[0] = acc;
}

} // namespace

extern "C" {

int ktv_cuda_measure_hw_baseline(KtvHwBaseline* out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    out->sm_major = prop.major;
    out->sm_minor = prop.minor;
    CUDA_CHECK(cudaMemGetInfo(&out->vram_free_bytes, &out->vram_total_bytes));

    const size_t vram_bytes = 1024ULL * 1024ULL * 1024ULL;
    float4 *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, vram_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, vram_bytes));
    CUDA_CHECK(cudaMemset(d_a, 1, vram_bytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const size_t n_f4 = vram_bytes / sizeof(float4);
    vram_copy_kernel<<<4096, 256>>>(d_a, d_b, n_f4);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < 10; ++i) {
        vram_copy_kernel<<<4096, 256>>>(d_a, d_b, n_f4);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    out->vram_copy_gbps = ((double)(2ULL * vram_bytes) * 10.0 / 1e9) / (ms * 1e-3);

    const size_t pcie_bytes = 512ULL * 1024ULL * 1024ULL;
    void *h_up = nullptr, *h_dn = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_up, pcie_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_dn, pcie_bytes, cudaHostAllocDefault));
    memset(h_up, 0x3A, pcie_bytes);

    cudaStream_t s_h2d, s_d2h;
    CUDA_CHECK(cudaStreamCreate(&s_h2d));
    CUDA_CHECK(cudaStreamCreate(&s_d2h));

    CUDA_CHECK(cudaMemcpyAsync(d_a, h_up, pcie_bytes, cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    CUDA_CHECK(cudaEventRecord(ev0, s_h2d));
    for (int i = 0; i < 8; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_a, h_up, pcie_bytes, cudaMemcpyHostToDevice, s_h2d));
    }
    CUDA_CHECK(cudaEventRecord(ev1, s_h2d));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    out->pcie_h2d_gbps = ((double)pcie_bytes * 8.0 / 1e9) / (ms * 1e-3);

    CUDA_CHECK(cudaMemcpyAsync(h_dn, d_b, pcie_bytes, cudaMemcpyDeviceToHost, s_d2h));
    CUDA_CHECK(cudaStreamSynchronize(s_d2h));
    CUDA_CHECK(cudaEventRecord(ev0, s_d2h));
    for (int i = 0; i < 8; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(h_dn, d_b, pcie_bytes, cudaMemcpyDeviceToHost, s_d2h));
    }
    CUDA_CHECK(cudaEventRecord(ev1, s_d2h));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    out->pcie_d2h_gbps = ((double)pcie_bytes * 8.0 / 1e9) / (ms * 1e-3);

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < 8; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_a, h_up, pcie_bytes, cudaMemcpyHostToDevice, s_h2d));
        CUDA_CHECK(cudaMemcpyAsync(h_dn, d_b, pcie_bytes, cudaMemcpyDeviceToHost, s_d2h));
    }
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    CUDA_CHECK(cudaStreamSynchronize(s_d2h));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    out->pcie_bidir_total_gbps = ((double)(2ULL * pcie_bytes) * 8.0 / 1e9) / (ms * 1e-3);

    cudaStreamDestroy(s_h2d);
    cudaStreamDestroy(s_d2h);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFreeHost(h_up);
    cudaFreeHost(h_dn);
    cudaFree(d_a);
    cudaFree(d_b);
    return 0;
}

double ktv_cuda_bench_stream_prefill_gbps(size_t layer_cold_bytes, int num_layers_sim) {
    /* Double-buffered PCIe 5.0 Layer-Major Streaming Prefill pipeline:
     * Streams `layer_cold_bytes` (~4.8 GiB = 286 cold experts/layer) in 512 MiB chunks
     * on copy_stream overlapped with compute_stream reading the previous chunk. */
    const size_t chunk_bytes = 512ULL * 1024ULL * 1024ULL;
    int chunks_per_layer = (int)((layer_cold_bytes + chunk_bytes - 1) / chunk_bytes);
    int total_chunks = chunks_per_layer * num_layers_sim;

    void* h_ring[2] = {nullptr, nullptr};
    uint4* d_ring[2] = {nullptr, nullptr};
    uint32_t* d_sink = nullptr;
    for (int i = 0; i < 2; ++i) {
        if (cudaHostAlloc(&h_ring[i], chunk_bytes, cudaHostAllocDefault) != cudaSuccess) return 0.0;
        memset(h_ring[i], 0x55 + i, chunk_bytes);
        if (cudaMalloc(&d_ring[i], chunk_bytes) != cudaSuccess) return 0.0;
    }
    cudaMalloc(&d_sink, sizeof(uint32_t));

    cudaStream_t s_copy, s_comp;
    cudaStreamCreate(&s_copy);
    cudaStreamCreate(&s_comp);
    cudaEvent_t ready[2], done[2], t0, t1;
    for (int i = 0; i < 2; ++i) {
        cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming);
    }
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);

    /* Warmup */
    cudaMemcpyAsync(d_ring[0], h_ring[0], chunk_bytes, cudaMemcpyHostToDevice, s_copy);
    cudaStreamSynchronize(s_copy);

    cudaEventRecord(t0);
    for (int c = 0; c < total_chunks; ++c) {
        int slot = c & 1;
        if (c >= 2) {
            cudaStreamWaitEvent(s_copy, done[slot], 0);
        }
        cudaMemcpyAsync(d_ring[slot], h_ring[slot], chunk_bytes, cudaMemcpyHostToDevice, s_copy);
        cudaEventRecord(ready[slot], s_copy);

        cudaStreamWaitEvent(s_comp, ready[slot], 0);
        prefill_touch_kernel<<<1024, 256, 0, s_comp>>>(d_ring[slot], d_sink, chunk_bytes / sizeof(uint4));
        cudaEventRecord(done[slot], s_comp);
    }
    cudaStreamSynchronize(s_copy);
    cudaStreamSynchronize(s_comp);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    double gbps = ((double)total_chunks * (double)chunk_bytes / 1e9) / (ms * 1e-3);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(ready[i]); cudaEventDestroy(done[i]);
        cudaFreeHost(h_ring[i]); cudaFree(d_ring[i]);
    }
    cudaFree(d_sink);
    cudaStreamDestroy(s_copy); cudaStreamDestroy(s_comp);
    return gbps;
}

KtvGraphMailbox* ktv_cuda_alloc_mailbox(void) {
    KtvGraphMailbox* mbox = nullptr;
    if (cudaHostAlloc(&mbox, sizeof(KtvGraphMailbox),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return nullptr;
    }
    memset(mbox, 0, sizeof(KtvGraphMailbox));
    return mbox;
}

void ktv_cuda_free_mailbox(KtvGraphMailbox* mbox) {
    if (mbox) cudaFreeHost(mbox);
}

KtvHeteroBenchResult ktv_cuda_run_graph_hetero_moe(
    KtvGraphMailbox* mbox,
    const KtvMxfp4ExpertPtrs* host_hot_experts,
    int num_hot_experts,
    const float* host_hidden_in,
    const float* ref_out,
    int n_tokens,
    int hidden_size,
    int inter_size,
    int warmup_iters,
    int bench_iters
) {
    KtvHeteroBenchResult res;
    memset(&res, 0, sizeof(res));

    struct GpuGroup {
        int expert_id;
        int count;
        int tok_idx[KTV_MAX_SPEC_TOKENS];
        float weights[KTV_MAX_SPEC_TOKENS];
    };
    GpuGroup groups[KTV_MAX_SPEC_TOKENS * KTV_TOP_K];
    int n_groups = 0;

    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < (int)mbox->top_k; ++k) {
            if (mbox->is_cpu[t][k]) continue;
            int eid = (int)mbox->expert_ids[t][k];
            if (eid >= num_hot_experts) continue;
            int found = -1;
            for (int g = 0; g < n_groups; ++g) {
                if (groups[g].expert_id == eid) { found = g; break; }
            }
            if (found < 0) {
                found = n_groups++;
                groups[found].expert_id = eid;
                groups[found].count = 0;
            }
            int c = groups[found].count++;
            groups[found].tok_idx[c] = t;
            groups[found].weights[c] = mbox->weights[t][k];
        }
    }
    res.gpu_unique_experts = (uint32_t)n_groups;

    const size_t gu_w_bytes = (size_t)inter_size * (hidden_size >> 1);
    const size_t gu_s_bytes = (size_t)inter_size * (hidden_size >> 5);
    const size_t dn_w_bytes = (size_t)hidden_size * (inter_size >> 1);
    const size_t dn_s_bytes = (size_t)hidden_size * (inter_size >> 5);

    struct DevBufs { uint8_t *gw, *gs, *uw, *us, *dw, *ds; };
    DevBufs* bufs = (DevBufs*)calloc((size_t)n_groups, sizeof(DevBufs));
    DevExpertDesc* h_descs = (DevExpertDesc*)calloc((size_t)n_groups, sizeof(DevExpertDesc));

    for (int g = 0; g < n_groups; ++g) {
        const KtvMxfp4ExpertPtrs& src = host_hot_experts[groups[g].expert_id];
        cudaMalloc(&bufs[g].gw, gu_w_bytes);
        cudaMalloc(&bufs[g].gs, gu_s_bytes);
        cudaMalloc(&bufs[g].uw, gu_w_bytes);
        cudaMalloc(&bufs[g].us, gu_s_bytes);
        cudaMalloc(&bufs[g].dw, dn_w_bytes);
        cudaMalloc(&bufs[g].ds, dn_s_bytes);

        cudaMemcpy(bufs[g].gw, src.gate_fp4, gu_w_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(bufs[g].gs, src.gate_scales, gu_s_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(bufs[g].uw, src.up_fp4, gu_w_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(bufs[g].us, src.up_scales, gu_s_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(bufs[g].dw, src.down_fp4, dn_w_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(bufs[g].ds, src.down_scales, dn_s_bytes, cudaMemcpyHostToDevice);

        h_descs[g].gw = bufs[g].gw; h_descs[g].gs = bufs[g].gs;
        h_descs[g].uw = bufs[g].uw; h_descs[g].us = bufs[g].us;
        h_descs[g].dw = bufs[g].dw; h_descs[g].ds = bufs[g].ds;
        h_descs[g].count = groups[g].count;
        for (int t = 0; t < groups[g].count; ++t) {
            h_descs[g].tok_idx[t] = groups[g].tok_idx[t];
            h_descs[g].weights[t] = groups[g].weights[t];
        }
    }

    DevExpertDesc* d_descs = nullptr;
    cudaMalloc(&d_descs, (size_t)n_groups * sizeof(DevExpertDesc));
    cudaMemcpy(d_descs, h_descs, (size_t)n_groups * sizeof(DevExpertDesc), cudaMemcpyHostToDevice);

    float *d_in = nullptr, *d_out = nullptr, *d_inter_all = nullptr;
    size_t act_bytes = (size_t)n_tokens * hidden_size * sizeof(float);
    cudaMalloc(&d_in, act_bytes);
    cudaMalloc(&d_out, act_bytes);
    cudaMalloc(&d_inter_all, (size_t)n_groups * KTV_MAX_SPEC_TOKENS * inter_size * sizeof(float));
    cudaMemcpy(d_in, host_hidden_in, act_bytes, cudaMemcpyHostToDevice);

    KtvGraphMailbox* d_mbox = nullptr;
    cudaHostGetDevicePointer(&d_mbox, mbox, 0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    /* Capture ENTIRE heterogeneous MoE step into ONE single CUDA Graph (only 4 graph nodes!) */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    cudaMemsetAsync(d_out, 0, act_bytes, stream);

    /* Node 1: Ring CPU Mailbox doorbell */
    ktv_mailbox_dispatch_kernel<<<1, 512, 0, stream>>>(d_mbox, d_in, n_tokens, hidden_size);

    /* Node 2 & 3: Single-launch batched coalesced SM120 hot experts with Blackwell PDL overlap! */
    if (n_groups > 0) {
        dim3 gu_grid((inter_size + 3) / 4, n_groups, 1);
        dim3 dn_grid((hidden_size + 3) / 4, n_groups, 1);
        ktv_launch_pdl(
            ktv_gpu_mxfp4_gate_up_silu_batched_kernel, gu_grid, dim3(128), 0, stream,
            d_descs, d_in, d_inter_all, hidden_size, inter_size
        );
        ktv_launch_pdl(
            ktv_gpu_mxfp4_down_add_batched_kernel, dn_grid, dim3(128), 0, stream,
            d_descs, d_inter_all, d_out, hidden_size, inter_size
        );
    }

    /* Node 4: Wait for CPU cold experts and fuse partial outputs inside the SAME graph */
    ktv_mailbox_merge_kernel<<<1, 512, 0, stream>>>(d_mbox, d_out, n_tokens, hidden_size);

    cudaStreamEndCapture(stream, &graph);
    if (cudaGraphInstantiate(&graph_exec, graph, 0) != cudaSuccess) {
        fprintf(stderr, "[ktv_cuda] cudaGraphInstantiate failed!\n");
        return res;
    }

    for (int i = 0; i < warmup_iters; ++i) {
        cudaGraphLaunch(graph_exec, stream);
        cudaStreamSynchronize(stream);
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double sum_ms = 0.0;
    double min_ms = 1e9;
    for (int i = 0; i < bench_iters; ++i) {
        cudaEventRecord(ev0, stream);
        cudaGraphLaunch(graph_exec, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
    }

    float* h_out = (float*)malloc(act_bytes);
    cudaMemcpy(h_out, d_out, act_bytes, cudaMemcpyDeviceToHost);

    double max_err = 0.0, dot = 0.0, n_a = 0.0, n_b = 0.0;
    int total = n_tokens * hidden_size;
    for (int i = 0; i < total; ++i) {
        double a = h_out[i];
        double b = ref_out[i];
        double e = fabs(a - b);
        if (e > max_err) max_err = e;
        dot += a * b;
        n_a += a * a;
        n_b += b * b;
    }

    res.ok = 1;
    res.avg_step_ms = sum_ms / (double)bench_iters;
    res.min_step_ms = min_ms;
    res.max_abs_err = max_err;
    res.cos_sim = (n_a > 0 && n_b > 0) ? (dot / (sqrt(n_a) * sqrt(n_b))) : 0.0;
    res.cpu_unique_experts = mbox->cpu_unique_experts_last;

    free(h_out);
    free(h_descs);
    cudaFree(d_descs);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_inter_all);
    for (int g = 0; g < n_groups; ++g) {
        cudaFree(bufs[g].gw); cudaFree(bufs[g].gs);
        cudaFree(bufs[g].uw); cudaFree(bufs[g].us);
        cudaFree(bufs[g].dw); cudaFree(bufs[g].ds);
    }
    free(bufs);
    return res;
}

} // extern "C"
