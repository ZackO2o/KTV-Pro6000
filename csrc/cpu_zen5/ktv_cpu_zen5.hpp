#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../common/ktv_mailbox.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle for the 9950X3D dual-CCD asymmetric cold-expert worker pool. */
typedef struct KtvZen5Pool KtvZen5Pool;

/* Create worker pool pinned to physical cores [first_core .. first_core + num_workers - 1]. */
KtvZen5Pool* ktv_zen5_pool_create(int num_workers, int first_core);
/* Wave 11B: Dual-CCD 9950X3D worker pool spanning CCD0+CCD1 physical cores (skips core 2 for ktv-cb-engine)
 * to saturate full dual-channel DDR5 read bandwidth (~70-76 GB/s > PCIe 5.0 ~55 GB/s)! */
KtvZen5Pool* ktv_zen5_pool_create_dual_ccd(int skip_core);
void ktv_zen5_pool_destroy(KtvZen5Pool* pool);

/* Wave 11B: Direct KTV-SC2-ROW Dual-CCD AVX512_BF16 Cold Expert Batch!
 * Computes `n_exps` cold experts directly from 17,981,440 B KTV-SC2-ROW RAM blobs into
 * packed `out_routes[total_routes, hidden_size]` (zero PCIe weight DMA, 0-race deterministic slots). */
void ktv_zen5_sc2_experts_bf16(
    KtvZen5Pool* pool,
    const uint8_t* const* exp_bases,
    const uint8_t* sc2_ovf_table,
    const int* exp_offs,
    const int* exp_cnts,
    const int* flat_toks,
    const float* flat_wts,
    int n_exps,
    const uint16_t* x_bf16,
    float* out_routes_f32,
    int hidden_size,
    int inter_size
);

/* Exact 0-ULP AVX-512 MXFP4 GEMM: Y[M, out_dim] = X[M, in_dim] @ W[out_dim, in_dim]^T.
 * Uses Zen 5 native 512-bit AVX-512 + 1-cycle vpshufb E2M1 LUT + NTA prefetching. */
void ktv_zen5_mxfp4_gemm(
    KtvZen5Pool* pool,
    const uint8_t* fp4_packed,
    const uint8_t* scales_e8m0,
    const float* x,
    float* y,
    int m_tokens,
    int out_dim,
    int in_dim
);

/* Compute full routed SwiGLU expert for M tokens sharing one expert read:
 * out[t] += weight[t] * down(silu(gate(x[t])) * up(x[t])). */
void ktv_zen5_mxfp4_expert_swiglu(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* expert,
    const float* const* x_ptrs,
    const float* weights,
    float* const* out_ptrs,
    int m_tokens,
    int hidden_size,
    int inter_size
);

/* Execute all cold experts listed in mailbox using Expert-Grouped Micro-Batching. */
uint32_t ktv_zen5_execute_mailbox_step(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* ram_experts,
    int num_experts,
    KtvGraphMailbox* mbox
);

/* Start / stop the background lock-free mailbox poller thread (pinned to CCD0 core 1). */
int ktv_zen5_mailbox_poller_start(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* ram_experts,
    int num_experts,
    KtvGraphMailbox* mbox,
    int poller_core
);
int ktv_zen5_mailbox_poller_start_multilayer(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* const* layer_ram_experts,
    int num_layers,
    int num_experts_per_layer,
    KtvGraphMailbox* mbox,
    int poller_core
);
void ktv_zen5_mailbox_poller_stop(KtvZen5Pool* pool, KtvGraphMailbox* mbox);

/* Measure real DDR5-6000 STREAM read/copy bandwidth (GB/s) across the worker pool. */
double ktv_zen5_measure_stream_gbps(KtvZen5Pool* pool, size_t bytes_total, int iters);

/* 0-ULP Zen 5 AVX-512 unpack for 64-block Scale2b groups (2048 FP4 weights per group). */
typedef struct KtvScale2bEscape {
    uint8_t idx_in_group;
    uint8_t exact_val;
} KtvScale2bEscape;

typedef struct KtvScale2bGroup {
    uint8_t base;
    uint8_t n_escapes;
    uint32_t escape_offset;
    uint8_t deltas[16];
} KtvScale2bGroup;

void ktv_zen5_scale2b_unpack(
    const KtvScale2bGroup* groups,
    int num_groups,
    const KtvScale2bEscape* escapes,
    uint8_t* out_scales,
    size_t num_blocks
);

#ifdef __cplusplus
}
#endif
