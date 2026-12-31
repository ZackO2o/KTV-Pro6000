#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTV_MAX_SPEC_TOKENS 128
#define KTV_TOP_K 6
#define KTV_HIDDEN_SIZE 5120
#define KTV_INTER_SIZE 2304

/*
 * Lock-free GPU <-> CPU Pinned Memory Mailbox for single-graph heterogeneous MoE.
 * Aligned to 64-byte cache lines to eliminate false sharing between GPU PCIe atomics
 * and 9950X3D CCD0/CCD1 polling cores.
 */
typedef struct __attribute__((aligned(64))) KtvGraphMailbox {
    /* Cacheline 0: GPU -> CPU doorbell (st.release.sys.global.u64) */
    volatile uint64_t seq_gpu;
    uint32_t layer_id;
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t top_k;
    volatile uint32_t stop_flag;
    uint8_t _pad0[32];

    /* Cacheline 1: CPU -> GPU completion (atomic release) */
    volatile uint64_t seq_cpu;
    uint64_t cpu_cycles_last;
    uint32_t cpu_unique_experts_last;
    uint32_t _pad1_u32;
    uint8_t _pad1[40];

    /* Routing table for M <= 12 tokens x Top-6 */
    uint16_t expert_ids[KTV_MAX_SPEC_TOKENS][KTV_TOP_K];
    uint8_t  is_cpu[KTV_MAX_SPEC_TOKENS][KTV_TOP_K];
    float    weights[KTV_MAX_SPEC_TOKENS][KTV_TOP_K];

    /* Input activations written by GPU before ringing seq_gpu (~240 KiB max) */
    float    hidden_in[KTV_MAX_SPEC_TOKENS][KTV_HIDDEN_SIZE];

    /* Cold-expert partial output accumulated by CPU before ringing seq_cpu (~240 KiB max) */
    float    hidden_out[KTV_MAX_SPEC_TOKENS][KTV_HIDDEN_SIZE];
} KtvGraphMailbox;

/* Compact descriptor for one MXFP4 routed expert (gate + up + down) in RAM or VRAM. */
typedef struct KtvMxfp4ExpertPtrs {
    const uint8_t* gate_fp4;    /* [inter, hidden/2] */
    const uint8_t* gate_scales; /* [inter, hidden/32] */
    const uint8_t* up_fp4;      /* [inter, hidden/2] */
    const uint8_t* up_scales;   /* [inter, hidden/32] */
    const uint8_t* down_fp4;    /* [hidden, inter/2] */
    const uint8_t* down_scales; /* [hidden, inter/32] */
} KtvMxfp4ExpertPtrs;

#ifdef __cplusplus
}
#endif
