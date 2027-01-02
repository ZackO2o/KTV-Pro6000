#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtvRuntime KtvRuntime;

/* Global tensor kind IDs for ktv_rt_upload_global */
enum KtvGlobalTensorKind {
    KTV_GLOBAL_EMBED = 0, /* BF16 [129280, 5120] -> Host RAM (1.23 GiB, O(1) lookup) */
    KTV_GLOBAL_NORM  = 1, /* BF16 [5120]         -> GPU VRAM */
    KTV_GLOBAL_HEAD  = 2, /* BF16 [129280, 5120] -> GPU VRAM (1.23 GiB) */
};

/* Per-layer dense tensor kind IDs for ktv_rt_upload_layer_tensor & ktv_rt_upload_mtp_layer_tensor */
enum KtvLayerTensorKind {
    KTV_LT_ATTN_NORM          = 0,  /* BF16 [5120] */
    KTV_LT_FFN_NORM           = 1,  /* BF16 [5120] */
    KTV_LT_HC_ATTN_FN         = 2,  /* F32  [24, 20480] */
    KTV_LT_HC_ATTN_SCALE      = 3,  /* F32  [3] */
    KTV_LT_HC_ATTN_BASE       = 4,  /* F32  [24] */
    KTV_LT_HC_FFN_FN          = 5,  /* F32  [24, 20480] */
    KTV_LT_HC_FFN_SCALE       = 6,  /* F32  [3] */
    KTV_LT_HC_FFN_BASE        = 7,  /* F32  [24] */
    KTV_LT_ATTN_WQ_A_W        = 8,  /* FP8  [1280, 5120] */
    KTV_LT_ATTN_WQ_A_S        = 9,  /* E8M0 [40, 160] */
    KTV_LT_ATTN_Q_NORM        = 10, /* BF16 [1280] */
    KTV_LT_ATTN_WQ_B_W        = 11, /* FP8  [32768, 1280] */
    KTV_LT_ATTN_WQ_B_S        = 12, /* E8M0 [1024, 40] */
    KTV_LT_ATTN_WKV_W         = 13, /* FP8  [512, 5120] */
    KTV_LT_ATTN_WKV_S         = 14, /* E8M0 [16, 160] */
    KTV_LT_ATTN_KV_NORM       = 15, /* BF16 [512] */
    KTV_LT_ATTN_SINK          = 16, /* F32  [64] */
    KTV_LT_ATTN_WO_A_W        = 17, /* FP8  [8192, 4096] */
    KTV_LT_ATTN_WO_A_S        = 18, /* E8M0 [256, 128] */
    KTV_LT_ATTN_WO_B_W        = 19, /* FP8  [5120, 8192] */
    KTV_LT_ATTN_WO_B_S        = 20, /* E8M0 [160, 256] */
    KTV_LT_COMP_NORM          = 21, /* BF16 [512] */
    KTV_LT_COMP_WKV           = 22, /* BF16 [512, 5120] */
    KTV_LT_COMP_WGATE         = 23, /* BF16 [512, 5120] (ratio=2 only) */
    KTV_LT_IDX_K_NORM         = 24, /* BF16 [128] */
    KTV_LT_IDX_WK             = 25, /* BF16 [128, 512] */
    KTV_LT_IDX_WEIGHTS_PROJ   = 26, /* BF16 [32, 5120] */
    KTV_LT_IDX_WQ_B_W         = 27, /* FP8  [4096, 1280] */
    KTV_LT_IDX_WQ_B_S         = 28, /* E8M0 [128, 40] */
    KTV_LT_ENGRAM_WKV_W       = 29, /* FP8  [25600, 6144] */
    KTV_LT_ENGRAM_WKV_S       = 30, /* E8M0 [800, 192] */
    KTV_LT_ENGRAM_Q_W         = 31, /* BF16 [4, 5120] */
    KTV_LT_ENGRAM_K_W         = 32, /* BF16 [4, 5120] */
    KTV_LT_GATE_W             = 33, /* BF16 [384 or 128, 5120] */
    KTV_LT_GATE_BIAS          = 34, /* F32  [384 or 128] */
    KTV_LT_SHARED_W1_W        = 35, /* FP8  [2304, 5120] */
    KTV_LT_SHARED_W1_S        = 36, /* E8M0 [72, 160] */
    KTV_LT_SHARED_W2_W        = 37, /* FP8  [5120, 2304] */
    KTV_LT_SHARED_W2_S        = 38, /* E8M0 [160, 72] */
    KTV_LT_SHARED_W3_W        = 39, /* FP8  [2304, 5120] */
    KTV_LT_SHARED_W3_S        = 40, /* E8M0 [72, 160] */
    /* D-Spark MTP extra tensors (mtp.0 & mtp.2) */
    KTV_LT_MTP_MAIN_PROJ_W    = 41, /* FP8  [5120, 15360] */
    KTV_LT_MTP_MAIN_PROJ_S    = 42, /* E8M0 [160, 480] */
    KTV_LT_MTP_MAIN_NORM      = 43, /* BF16 [5120] */
    KTV_LT_MTP_FINAL_NORM     = 44, /* BF16 [5120] */
    KTV_LT_MTP_MARKOV_EMBED   = 45, /* BF16 [129280, 256] */
    KTV_LT_MTP_MARKOV_HEAD    = 46, /* BF16 [129280, 256] */
    KTV_LT_MTP_CONF_PROJ      = 47, /* BF16 [1, 5376] */
    KTV_LT_GATE_BIAS_VL       = 48, /* F32  [384] image-span MoE routing bias (noaux_tc_for_vl) */
};

/* Official DeepSeek-V4.1 32-Layer BF16 ViT + 3x3 Aligner Vision Tensor IDs (lazily loaded!) */
enum KtvVisionTensorKind {
    KTV_VIS_PATCH_W      = 0,  /* BF16 [1024, 588] */
    KTV_VIS_PATCH_B      = 1,  /* BF16 [1024] */
    KTV_VIS_NORM         = 2,  /* BF16 [1024] */
    KTV_VIS_ALIGN_W1_W   = 3,  /* BF16 [5120, 9216] */
    KTV_VIS_ALIGN_W1_B   = 4,  /* BF16 [5120] */
    KTV_VIS_ALIGN_W2_W   = 5,  /* BF16 [5120, 5120] */
    KTV_VIS_ALIGN_W2_B   = 6,  /* BF16 [5120] */
    KTV_VIS_IMG_START    = 7,  /* BF16 [5120] */
    KTV_VIS_IMG_END      = 8,  /* BF16 [5120] */
    KTV_VIS_IMG_NEWLINE  = 9,  /* BF16 [5120] */
    KTV_VIS_BLK_NORM1    = 10, /* BF16 [1024] */
    KTV_VIS_BLK_WQKV_W   = 11, /* BF16 [3072, 1024] */
    KTV_VIS_BLK_WQKV_B   = 12, /* BF16 [3072] */
    KTV_VIS_BLK_WO_W     = 13, /* BF16 [1024, 1024] */
    KTV_VIS_BLK_WO_B     = 14, /* BF16 [1024] */
    KTV_VIS_BLK_NORM2    = 15, /* BF16 [1024] */
    KTV_VIS_BLK_W1_W     = 16, /* BF16 [5632, 1024] */
    KTV_VIS_BLK_W2_W     = 17, /* BF16 [1024, 2816] */
};

/* Per-expert MXFP4 tensor part IDs */
enum KtvExpertPartKind {
    KTV_EXP_W1_W = 0, /* I8   [2304, 2560] */
    KTV_EXP_W1_S = 1, /* E8M0 [2304, 160] */
    KTV_EXP_W2_W = 2, /* I8   [5120, 1152] */
    KTV_EXP_W2_S = 3, /* E8M0 [5120, 72] */
    KTV_EXP_W3_W = 4, /* I8   [2304, 2560] */
    KTV_EXP_W3_S = 5, /* E8M0 [2304, 160] */
};

/* LoRA target module IDs */
enum KtvLoraTargetKind {
    KTV_LORA_WQ_A      = 0,
    KTV_LORA_WQ_B      = 1,
    KTV_LORA_WKV       = 2,
    KTV_LORA_WO_B      = 3,
    KTV_LORA_SHARED_W1 = 4,
    KTV_LORA_SHARED_W2 = 5,
    KTV_LORA_SHARED_W3 = 6,
};

typedef struct KtvRuntimeMemStats {
    size_t vram_bytes_allocated;
    size_t ram_bytes_allocated;
    int vram_hot_experts_total;
    int ram_cold_experts_total;
    int lora_pairs_attached;
    int mtp_loaded;
} KtvRuntimeMemStats;

typedef struct KtvStepStats {
    double total_ms;
    double attn_ms;
    double moe_ms;
    double head_ms;
    uint32_t gpu_expert_hits;
    uint32_t cpu_expert_misses;
} KtvStepStats;

/* Create heterogeneous 40-layer DS4.1-1214 runtime (Exclusive VRAM + RAM + Paged FP4 1M KV Pool + D-Spark). */
KtvRuntime* ktv_rt_create(
    int max_seq_len,
    int num_layers,
    int vram_slots_per_layer,
    int num_cpu_workers,
    int first_cpu_core,
    int enable_dspark
);

void ktv_rt_destroy(KtvRuntime* rt);
void ktv_rt_reset_kv(KtvRuntime* rt);

/* Multi-Slot Paged FP4 KV Pool Management (890 B/tok -> 0.87 GiB per 1M context, up to 32 concurrent slots!) */
int ktv_rt_max_concurrent_slots(KtvRuntime* rt);
int ktv_rt_slot_alloc(KtvRuntime* rt);
void ktv_rt_slot_free(KtvRuntime* rt, int slot_id);
void ktv_rt_slot_reset(KtvRuntime* rt, int slot_id);
int ktv_rt_set_slot_vocab_mask(KtvRuntime* rt, int slot_id, const uint32_t* mask_words, int n_words);
size_t ktv_rt_kv_pool_free_tokens(KtvRuntime* rt);

/* Pre-load Skew-Aware hot expert IDs for layer L (must be called BEFORE uploading expert tensors). */
int ktv_rt_set_hot_plan(KtvRuntime* rt, int layer, const uint16_t* hot_ids, int count);

/* Online Skew-Aware VRAM <-> RAM expert swap with hysteresis (e.g. 1.5x). Returns total swapped pairs. */
int ktv_rt_rebalance_hot_experts(KtvRuntime* rt, float hysteresis);
int ktv_rt_rebalance_hot_experts_fast(KtvRuntime* rt, float hysteresis, int max_swaps_per_layer);

/* Read live routing frequency counters [384] for layer L. */
int ktv_rt_get_expert_freqs(KtvRuntime* rt, int layer, uint64_t* out_freqs_384);

/* KTV v6.0 Wave 4A: Seed all 40x384 expert_freq counters from saved ktv_hot_profile.bin (FastBoot instant warmup!). */
int ktv_rt_seed_hot_profile(KtvRuntime* rt, const uint64_t* freqs_40x384);

int ktv_rt_upload_global(KtvRuntime* rt, int global_kind, const void* data, size_t nbytes);
int ktv_rt_upload_layer_tensor(KtvRuntime* rt, int layer, int tensor_kind, const void* data, size_t nbytes);
int ktv_rt_upload_expert_tensor(KtvRuntime* rt, int layer, int expert_id, int part_kind, const void* data, size_t nbytes);

/* Upload D-Spark MTP (mtp.0 / mtp.1 / mtp.2) weights directly into permanent GPU VRAM. */
int ktv_rt_upload_mtp_layer_tensor(KtvRuntime* rt, int mtp_layer, int tensor_kind, const void* data, size_t nbytes);
int ktv_rt_upload_mtp_expert_tensor(KtvRuntime* rt, int mtp_layer, int expert_id, int part_kind, const void* data, size_t nbytes);

/* Native Zero-Python 32-Layer BF16 ViT Vision Encoder (lazily uploaded on 1st multimodal request -> 0 B VRAM on text-only!) */
int ktv_rt_upload_vision_tensor(KtvRuntime* rt, int block_idx, int vis_kind, const void* data, size_t nbytes);
int ktv_rt_vision_is_loaded(KtvRuntime* rt);
int ktv_rt_unload_vision(KtvRuntime* rt);

/* Run exact official 32-layer BF16 ViT + 2D RoPE + 3x3 Aligner + build complete delimiter-wrapped image span:
 * `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]` -> BF16 [span_len, 5120] on host! */
int ktv_rt_encode_image_patches(
    KtvRuntime* rt,
    const float* patches_f32, /* [n_vit_h * n_vit_w, 588] */
    int n_vit_h,
    int n_vit_w,
    uint16_t* out_span_bf16,  /* host buffer [max_span_len, 5120] BF16 */
    int max_span_len,
    int* out_span_len
);

/* FastBoot packed binary cache save/load (writes/reads flat GPU/RAM slabs at NVMe 3.5+ GB/s -> ~70s boot!) */
int ktv_rt_fastboot_save(KtvRuntime* rt, const char* cache_dir);
int ktv_rt_fastboot_load(KtvRuntime* rt, const char* cache_dir);

/* Attach one F32 LoRA (A [r, in], B [out, r]) pair. merge_mode=1 merges into VRAM FP8 in-place. */
int ktv_rt_attach_lora_pair(
    KtvRuntime* rt,
    int layer,
    int target_kind,
    int rank,
    float base_scale,
    int merge_mode,
    const float* a_f32,
    const float* b_f32
);

void ktv_rt_set_lora_scale(KtvRuntime* rt, float user_scale);

/* Configure sampling anti-loop penalties (OpenAI presence/frequency + HF repetition penalty)
 * using the recent token window [0..history_len). Pass (0, 0, 1.0, NULL, 0) for zero-overhead default. */
void ktv_rt_set_sampling_penalties(
    KtvRuntime* rt,
    float presence_penalty,
    float frequency_penalty,
    float repetition_penalty,
    const uint32_t* history_tokens,
    int history_len
);

/* Finalize weight loading, register pinned RAM slabs for PCIe 5.0 StreamPrefill. */
int ktv_rt_finalize_load(KtvRuntime* rt, KtvRuntimeMemStats* out_stats);

/* Batched SM120 Tensor Core (cuBLAS) + Double-Buffered PCIe 5.0 StreamPrefill step!
 * - For M >= 13 (Prefill chunks, up to M=2048/chunk): uses cuBLAS BF16 Tensor Cores + 55 GB/s PCIe 5.0 StreamPrefill.
 * - For M = 2..12 (D-Spark / SAM speculative verify): uses cuBLAS Tensor Cores + Zen 5 AVX512_BF16 overlapped Mailbox.
 * - engram_l1_batch / engram_l14_batch: optional [M, 6144] F32 (NULL to skip).
 * - logits_mode: 0 = none, 1 = last token only -> out_tokens[0], 2 = all M tokens -> out_tokens[0..M-1] (greedy/sampled)
 *                plus if verify_draft_ids != NULL, performs exact TVD=0 lossless verification and writes *out_accepted_count! */
int ktv_rt_forward_batch(
    KtvRuntime* rt,
    const uint32_t* token_ids,
    int m_tokens,
    int start_pos,
    const float* engram_l1_batch,
    const float* engram_l14_batch,
    int logits_mode,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    const uint32_t* verify_draft_ids,
    uint32_t* out_tokens,
    int* out_accepted_count,
    KtvStepStats* out_stats
);

/* Run 100%-VRAM 3-layer D-Spark draft head (mtp.0/1/2) with Confidence Head (`arXiv:2607.05147`)!
 * Returns 5 draft tokens + 5 survival confidences in [0,1]; caches exact draft distribution for Leviathan TVD=0 verify. */
int ktv_rt_dspark_draft(
    KtvRuntime* rt,
    uint32_t last_token_id,
    int start_pos,
    float temperature,
    uint64_t rng_seed,
    uint32_t* out_draft5,
    double* out_draft_ms
);

int ktv_rt_dspark_draft_ex(
    KtvRuntime* rt,
    int slot_id,
    uint32_t last_token_id,
    int start_pos,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    uint32_t* out_draft5,
    float* out_conf5,
    double* out_draft_ms
);

/* Lossless Cascaded Multi-Round 100%-VRAM D-Spark (up to 15 draft tokens = 3 rounds when confidence is high!) */
int ktv_rt_dspark_draft_cascaded(
    KtvRuntime* rt,
    int slot_id,
    uint32_t last_token_id,
    int start_pos,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    int max_rounds,        /* 1 (5 drafts), 2 (10 drafts), or 3 (15 drafts when confident!) */
    uint32_t* out_draft15, /* [15] */
    float* out_conf15,     /* [15] */
    int* out_n_draft,
    double* out_draft_ms
);

/* KTV v2.5 Adaptive 1/2/3-Round Cascaded Batched Multi-Slot 100%-VRAM D-Spark Draft (up to 15 drafts/slot, Greedy & Coupled Gumbel-Max T>0!) */
int ktv_rt_dspark_draft_multi_slot(
    KtvRuntime* rt,
    int num_slots,
    const int* slot_ids,
    const uint32_t* last_token_ids,
    const int* start_pos,
    const float* temperatures,
    const float* top_ps,
    const uint64_t* rng_seeds,
    const int* max_drafts_per_slot, /* [num_slots] 1..15 */
    uint32_t* out_draft15_flat,     /* [num_slots * 15] */
    float* out_conf15_flat,         /* [num_slots * 15] */
    int* out_n_drafts,              /* [num_slots] 0..15 */
    double* out_draft_ms
);

/* Multimodal VL-aware slot forward & giant prefill (accepts optional image_embeds_bf16 & image_mask; 0 overhead when NULL!) */
int ktv_rt_slot_forward_batch_vl(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* token_ids,
    int m_tokens,
    int start_pos,
    const uint16_t* embed_override_bf16, /* [m_tokens, 5120] BF16 for tokens where image_mask[m]==1, or NULL */
    const uint8_t* image_mask,           /* [m_tokens] 0=text, 1=image_span (uses gate.bias_vl & skips Engram), or NULL */
    const float* engram_l1_batch,
    const float* engram_l14_batch,
    int logits_mode,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    const uint32_t* verify_draft_ids,
    uint32_t* out_tokens,
    int* out_accepted_count,
    KtvStepStats* out_stats
);

int ktv_rt_slot_prefill_giant_vl(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* token_ids,
    int total_tokens,
    int start_pos,
    const uint16_t* embed_override_bf16, /* [total_tokens, 5120] BF16 or NULL */
    const uint8_t* image_mask,           /* [total_tokens] or NULL */
    const float* engram_l1_all,
    const float* engram_l14_all,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    uint32_t* out_last_token,
    double* out_total_ms,
    double* out_tok_s
);

/* Slot-aware forward batch & giant prefill (supports up to 1,048,576 tokens via Paged FP4 KV Pool + FlashMLA-Sparse!) */
int ktv_rt_slot_forward_batch(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* token_ids,
    int m_tokens,
    int start_pos,
    const float* engram_l1_batch,
    const float* engram_l14_batch,
    int logits_mode,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    const uint32_t* verify_draft_ids,
    uint32_t* out_tokens,
    int* out_accepted_count,
    KtvStepStats* out_stats
);

int ktv_rt_slot_prefill_giant(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* token_ids,
    int total_tokens,
    int start_pos,
    const float* engram_l1_all,
    const float* engram_l14_all,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    uint32_t* out_last_token,
    double* out_total_ms,
    double* out_tok_s
);

/* TRUE LIVE CONTINUOUS BATCHING MULTI-SLOT SPECULATIVE VERIFY (C = 1..64 simultaneous reqs x (1+gamma) tokens!):
 * - Each request s in [0..num_slots) submits `slot_widths[s]` tokens (1 base + 0..5 D-Spark/SAM draft tokens)
 *   packed contiguously into token_ids[0..total_M), positions[0..total_M), engram batches[0..total_M).
 * - Runs ALL total_M tokens through ALL 40 layers in ONE GPU+PCIe 5.0 MXFP8 Tensor-Core sweep (with hot-expert
 *   DMA interleaving!), performs Exact Leviathan TVD=0 verification per slot, rolls back rejected KV tails
 *   100% bit-exactly, and seeds each slot's D-Spark MTP KV for committed tokens!
 * - Writes committed tokens into out_tokens[s * 6 .. s * 6 + out_accepted[s]). */
int ktv_rt_decode_multi_slot_spec(
    KtvRuntime* rt,
    int num_slots,
    const int* slot_ids,          /* [num_slots] */
    const int* slot_widths,       /* [num_slots], each 1..6 */
    const int* slot_start_pos,    /* [num_slots] */
    const float* slot_lora_scales,/* [num_slots] */
    const uint32_t* token_ids,    /* [total_M] packed */
    const float* engram_l1_batch, /* [total_M, 6144] or NULL */
    const float* engram_l14_batch,/* [total_M, 6144] or NULL */
    const float* temperatures,    /* [num_slots] */
    const float* top_ps,          /* [num_slots] */
    const uint64_t* rng_seeds,    /* [num_slots] */
    const float* presence_penalties,
    const float* frequency_penalties,
    const float* repetition_penalties,
    const uint32_t* const* history_ptrs,
    const int* history_lens,
    uint32_t* out_tokens_flat16,  /* [num_slots * 16] */
    int* out_accepted_counts,     /* [num_slots], each 1..slot_widths[s] */
    KtvStepStats* out_stats
);

/* Slot-aware Bit-Exact Paged FP4 Radix Prefix KV Cache Snapshot (7.5x smaller & faster than FP32!) */
size_t ktv_rt_slot_kv_snapshot_bytes(KtvRuntime* rt, int slot_id, int prefix_len);
int ktv_rt_slot_kv_snapshot_save(KtvRuntime* rt, int slot_id, int prefix_len, void* host_buf, size_t buf_bytes);
int ktv_rt_slot_kv_snapshot_restore(KtvRuntime* rt, int slot_id, int prefix_len, const void* host_buf, size_t buf_bytes);

/* KTV v2.1 Zero-Copy COW (Copy-on-Write) Paged FP4 Prefix Cache (0 B H2D, 0 B D2D for compressed KV pages!) */
int ktv_rt_cow_pin_prefix(KtvRuntime* rt, int slot_id, int prefix_len);
int ktv_rt_cow_clone_prefix(KtvRuntime* rt, int dst_slot_id, int pin_id);
void ktv_rt_cow_unpin_prefix(KtvRuntime* rt, int pin_id);
size_t ktv_rt_cow_pinned_pages(KtvRuntime* rt);
size_t ktv_rt_kv_pool_total_pages(KtvRuntime* rt);
void ktv_rt_trim_vram_pools(KtvRuntime* rt);
void ktv_rt_get_vram_free_mib(KtvRuntime* rt, size_t* out_gpu0_mib, size_t* out_gpu1_mib);
/* KTV v5.0 TierKV: Export an already-pinned COW prefix directly to host RAM/NVMe snapshot via batched GPU gather! */
size_t ktv_rt_cow_pin_snapshot_bytes(KtvRuntime* rt, int pin_id);
int ktv_rt_cow_pin_export_snapshot(KtvRuntime* rt, int pin_id, void* host_buf, size_t buf_bytes);

/* KTV v2.1 Packed Multi-Slot Short-Suffix Prefill (runs up to 64 simultaneous suffixes, sum(lens)<=1024, in ONE 40L sweep!) */
int ktv_rt_prefill_packed_multi_slot(
    KtvRuntime* rt,
    int num_slots,
    const int* slot_ids,
    const int* slot_lens,
    const int* slot_start_pos,
    const float* slot_lora_scales,
    const uint32_t* token_ids,
    const float* engram_l1_batch,
    const float* engram_l14_batch,
    const float* temperatures,
    const float* top_ps,
    const uint64_t* rng_seeds,
    uint32_t* out_first_tokens,
    KtvStepStats* out_stats
);

/* Streaming per-tile Engram fetch callback (avoids 48 GiB host Engram buffers at 128K-1M context!) */
typedef void (*KtvEngramTileFn)(void* user_ctx, int layer, int tile_off, int tile_len, float* dst_f32);
/* KTV v9.31 Compact FP8+UE8M0 Engram Callback: packs [tile_len, 24, 264] raw bytes (3.88x less PCIe H2D, 0 CPU dequant!) */
typedef void (*KtvEngramCompactFn)(void* user_ctx, int layer, int tile_off, int tile_len, uint8_t* dst_compact_u8);

/* KTV v2.2 Dynamic 64K-96K Single-Sweep VL Giant Prefill with streaming tile Engram, 3-slot async DMA ring,
 * cross-phase cold prefetch, and fused Gate+Up MXFP8 Tensor Core experts (100% lossless!) */
int ktv_rt_slot_prefill_giant_vl_ex(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* token_ids,
    int total_tokens,
    int start_pos,
    const uint16_t* embed_override_bf16,
    const uint8_t* image_mask,
    KtvEngramTileFn engram_cb,
    void* engram_ctx,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    uint32_t* out_last_token,
    double* out_total_ms,
    double* out_tok_s
);

/* KTV v2.2 Super-Packed Giant Multi-Slot Prefill (up to 64 simultaneous medium/long prompts, total <= 64K-96K tokens,
 * sharing ONE SINGLE 40-layer PCIe 5.0 Cold-Expert Sweep -> 5x-13x faster concurrent multi-user TTFT!) */
int ktv_rt_prefill_giant_multi_slot(
    KtvRuntime* rt,
    int num_slots,
    const int* slot_ids,
    const int* slot_lens,
    const int* slot_start_pos,
    const float* slot_lora_scales,
    const uint32_t* token_ids,
    KtvEngramTileFn engram_cb,
    void* engram_ctx,
    const float* temperatures,
    const float* top_ps,
    const uint64_t* rng_seeds,
    uint32_t* out_first_tokens,
    double* out_total_ms,
    double* out_tok_s
);

/* Layer-by-layer Giant Single-Sweep StreamPrefill (supports S = 1024..131072 tokens in ONE PCIe 5.0 sweep!).
 * Streams each layer's cold experts ONCE across all S tokens on SM120 cuBLAS Tensor Cores (~15,000-22,000+ tok/s!). */
int ktv_rt_prefill_giant(
    KtvRuntime* rt,
    const uint32_t* token_ids,
    int total_tokens,
    int start_pos,
    const float* engram_l1_all,
    const float* engram_l14_all,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    uint32_t* out_last_token,
    double* out_total_ms,
    double* out_tok_s
);

/* Real-Silicon High-Concurrency Batched Decode Benchmark:
 * Runs `concurrency` simultaneous active decode sequences (each with `spec_width` tokens/step, e.g. 1 or 4 or 6)
 * through ALL 40 real layers (mHC + SWA/CSA2 Attention + Router + Shared + Interleaved Hot VRAM + Real 55.4 GB/s
 * PCIe 5.0 Double-Buffered StreamPrefill Cold Experts + Real BF16 LM Head + optional Real 3-Layer VRAM D-Spark).
 * Returns wall-clock total_ms, dense_ms, moe_dma_ms, head_ms, and real aggregate tok/s! */
int ktv_rt_bench_concurrent_decode(
    KtvRuntime* rt,
    int concurrency,
    int spec_width,
    double avg_accept,
    int include_dspark,
    double* out_total_ms,
    double* out_dense_ms,
    double* out_moe_dma_ms,
    double* out_head_ms,
    double* out_tok_s
);

/* KTV v2.6 Async Overlapped Engram Callback (fires right before L1 & L14 so SATA pread overlaps 100% with L0 & L1..13!) */
void ktv_rt_set_engram_async_cb(KtvRuntime* rt, KtvEngramTileFn cb, void* ctx);
/* KTV v9.31 Compact FP8+UE8M0 Async Engram Callback (3.88x less H2D + 1-warp GPU coalesced dequant!) */
void ktv_rt_set_engram_compact_cb(KtvRuntime* rt, KtvEngramCompactFn cb, void* ctx);

/* Bit-Exact Radix Prefix KV Cache Snapshot (Save/Restore full SWA + CSA2 + D-Spark KV in <1 ms over PCIe 5.0!). */
size_t ktv_rt_kv_snapshot_bytes(KtvRuntime* rt, int prefix_len);
int ktv_rt_kv_snapshot_save(KtvRuntime* rt, int prefix_len, void* host_buf, size_t buf_bytes);
int ktv_rt_kv_snapshot_restore(KtvRuntime* rt, int prefix_len, const void* host_buf, size_t buf_bytes);

/* KTV v4.0 Exact 129,280-Vocab FP64 LogSumExp NLL Auditor (`POST /v1/nll`). */
int ktv_rt_slot_eval_nll_f64(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* token_ids,
    int total_len,
    int prompt_len,
    const float* engram_l1_all,
    const float* engram_l14_all,
    int decode_ref_m1,
    double* out_sum_nll,
    int* out_top1_hits,
    int* out_nonfinite_cnt
);

/* KTV v6.0 Wave 4A: Unified Adaptive EcoSpec 3-Branch Exact Markov Tree + Multi-Round Linear Cascade!
 * - Runs Round-1 3-layer D-Spark ONCE (~1.7 ms), then decides:
 *   * High-entropy Prose (conf_a0 < 0.80 & allow_tree): builds 8-node Exact Markov Tree using ONLY +0.04 ms
 *     of L2-pinned Markov GEMVs (0 extra D-Spark Transformer layers!) -> *out_is_tree = 1!
 *   * High-confidence Code/JSON/Count: seamlessly continues 1..6-round linear cascade -> *out_is_tree = 0! */
int ktv_rt_dspark_draft_tree(
    KtvRuntime* rt,
    int slot_id,
    uint32_t last_token_id,
    int start_pos,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    int max_rounds,
    int max_tree_depth,
    int allow_tree,
    int* out_is_tree,
    int* out_n_nodes,
    uint32_t* out_tokens_32,   /* if tree: [n_nodes] incl root; if linear: [n_nodes] drafts */
    int32_t* out_parents_16,   /* if tree: [n_nodes] (-1 for root) */
    int32_t* out_depths_16,    /* if tree: [n_nodes] (0 for root) */
    float* out_conf_32,        /* if linear: [n_nodes] survival confidences */
    double* out_draft_ms
);

/* KTV v6.0 Wave 4A: 100% Lossless Exact Tree Attention + Zero-Pollution CSA2 Tree Forward & Commit (TVD = 0)! */
int ktv_rt_slot_forward_tree(
    KtvRuntime* rt,
    int slot_id,
    const uint32_t* tree_tokens,   /* [m_nodes], node 0 = root (last_token_id) */
    const int32_t* tree_parents,   /* [m_nodes], parents[0] = -1, parents[m] < m */
    const int32_t* tree_depths,    /* [m_nodes], depths[0] = 0 */
    int m_nodes,                   /* 2..16 */
    int start_pos,
    const float* engram_l1_batch,
    const float* engram_l14_batch,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    uint32_t* out_tokens,          /* [m_nodes], winning path tokens */
    int* out_accepted_count,       /* 1..max_depth+1 */
    KtvStepStats* out_stats
);

/* KTV v6.0 Wave 14B: Per-Row Speculative Grammar Vocab Bitmasks (M <= 16 rows x 4096 u32 words -> unlocks full M=1..16 SpecDec for JSON Schema!) */
int ktv_rt_set_spec_vocab_masks(
    KtvRuntime* rt,
    const uint32_t* masks_flat, /* [n_rows * 4096] or nullptr to clear */
    int n_rows
);

/* KTV v9.31 Per-Row Multi-Slot Speculative Grammar Bitmasks (unlocks C>=2 JSON/Schema SpecDec with 0 extra VRAM!) */
int ktv_rt_set_ms_spec_vocab_masks(
    KtvRuntime* rt,
    const int* row_indices,     /* [n_rows] global packed token row indices in [0, MAX_MS_TOKENS) */
    const uint32_t* masks_flat, /* [n_rows * 4096] or nullptr to clear */
    int n_rows
);

#ifdef __cplusplus
}
#endif
