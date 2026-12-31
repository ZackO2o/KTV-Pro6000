#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../common/ktv_mailbox.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtvHwBaseline {
    double vram_copy_gbps;
    double pcie_h2d_gbps;
    double pcie_d2h_gbps;
    double pcie_bidir_total_gbps;
    int sm_major;
    int sm_minor;
    size_t vram_total_bytes;
    size_t vram_free_bytes;
} KtvHwBaseline;

typedef struct KtvHeteroBenchResult {
    int ok;
    double avg_step_ms;
    double min_step_ms;
    double max_abs_err;
    double cos_sim;
    uint32_t gpu_unique_experts;
    uint32_t cpu_unique_experts;
} KtvHeteroBenchResult;

/* Measure RTX PRO 6000 GDDR7 copy BW and PCIe 5.0 x16 H2D / D2H / full-duplex BW. */
int ktv_cuda_measure_hw_baseline(KtvHwBaseline* out);

/* Benchmark Pure-GPU Layer-Major Streaming Prefill (PCIe 5.0 double-buffered H2D stream
 * of RAM-resident experts overlapped with GPU compute, projecting 64K macro-chunk tok/s). */
double ktv_cuda_bench_stream_prefill_gbps(size_t layer_cold_bytes, int num_layers_sim);

/* Allocate / free GPU-mapped Pinned Memory GraphMailbox. */
KtvGraphMailbox* ktv_cuda_alloc_mailbox(void);
void ktv_cuda_free_mailbox(KtvGraphMailbox* mbox);

/* Run live end-to-end CUDA Graph captured heterogeneous MoE layer benchmark
 * (GPU SM120 hot experts + Pinned GraphMailbox + Zen 5 AVX-512 cold experts in parallel)
 * and verify output accuracy against provided scalar reference `ref_out[n_tokens * hidden]`. */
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
);

#ifdef __cplusplus
}
#endif
