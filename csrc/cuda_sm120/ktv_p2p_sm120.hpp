#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTV_P2P_MAX_RANKS 8
#define KTV_P2P_SLOTS 2

typedef struct KtvP2pArgmaxSlot {
    float val;
    int32_t idx;
} KtvP2pArgmaxSlot;

typedef struct KtvP2pContext {
    int world_size;
    int devices[KTV_P2P_MAX_RANKS];
    size_t slot_bytes;
    void* peer_buf[KTV_P2P_MAX_RANKS][KTV_P2P_SLOTS];
    uint32_t* peer_flags[KTV_P2P_MAX_RANKS];
    KtvP2pArgmaxSlot* peer_argmax[KTV_P2P_MAX_RANKS][KTV_P2P_SLOTS];
    uint32_t epoch;
} KtvP2pContext;

typedef struct KtvP2pBenchResult {
    int ok;
    int world_size;
    double ar_16k_us;
    double ar_256k_us;
    double ar_256k_gbps;
    double argmax_us;
    double max_abs_err;
    int argmax_exact;
    int graph_ok;
} KtvP2pBenchResult;

int ktv_p2p_init(KtvP2pContext* ctx, const int* devices, int world_size, size_t max_bytes);
void ktv_p2p_destroy(KtvP2pContext* ctx);

/*
 * CUDA-Graph-capturable Zero-NCCL Direct BAR1 P2P AllReduce (FP32):
 *  - <= 32 KiB: 1-CTA low-latency direct BAR1 push/pull with st.release.sys / ld.acquire.sys
 *  - >  32 KiB: 2-Hop Pairwise Recursive-Doubling (strictly 1-to-1 per hop, avoids PCIe 5.0
 *               Root Port credit collapse on multi-GPU workstations).
 */
int ktv_p2p_allreduce_f32(
    KtvP2pContext* ctx,
    float* const* d_ptrs,
    size_t count,
    cudaStream_t* streams
);

/* 40-byte Sharded Argmax P2P across ranks (avoids multi-MB logit gather). */
int ktv_p2p_sharded_argmax_f32(
    KtvP2pContext* ctx,
    const float* const* d_local_logits,
    int local_vocab,
    int32_t* const* d_global_best_idx,
    cudaStream_t* streams
);

/* End-to-end real-silicon verification + CUDA Graph capture + latency/BW benchmark. */
KtvP2pBenchResult ktv_p2p_verify_and_bench(int world_size);

#ifdef __cplusplus
}
#endif
