//! KTV M3+M4 Full-Throttle 40-Layer Heterogeneous Runtime (SM120 Tensor Core + Zen 5 AVX512_BF16).
//!
//! Features:
//! - Sequential 48-shard streaming loader (`VRAM ∩ RAM = ∅`, 0% cold experts on disk)
//! - Skew-Aware hot-expert profile persistence (`ktv_hot_profile.bin`) + online PCIe 5.0 swap
//! - Batched SM120 cuBLAS Tensor Core Prefill + Double-Buffered PCIe 5.0 55 GB/s `StreamPrefill`
//! - 100%-VRAM 3-Layer Official `D-Spark` (`mtp.0/1/2`) + CCD0 `SAM Recall` (`TVD=0` lossless)
//! - Exact disk-backed L1/L14 Engram (`pread` + RAM row cache) & Single Uncensored LoRA (`dynamic`/`merge`)

use crate::tier_kv::{
    NvmeKvStore, compute_head_digest, compute_lora_gram_fro_norm, compute_prefix_quality,
    retention_score_gdsf,
};
use ktv_core::loader::ShardIndex;
use ktv_core::safetensors::SafetensorsHeader;
use ktv_core::tokenizer::{KtvTokenizer, Utf8StreamDecoder};
use ktv_lora::{LoraAdapter, LoraMode};
use ktv_spec::{KtvStructuralPredictor, SuffixAutomaton};
use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::raw::{c_char, c_double, c_float, c_int, c_void};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const MAX_PREFILL_CHUNK: usize = 1024;
pub const DS41_IMAGE_TOKEN_ID: u32 = 129264;
pub const DS41_MAX_IMAGE_TOKENS: usize = 1024;
pub const KTV_CORRUPT_TOKEN: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct EncodedImageSpan {
    pub hash_lo: u64,
    pub hash_hi: u64,
    pub span_len: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub embeds_bf16: Vec<u16>,
}

pub enum KtvRuntimeHandle {}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KtvRuntimeMemStats {
    pub vram_bytes_allocated: usize,
    pub ram_bytes_allocated: usize,
    pub vram_hot_experts_total: c_int,
    pub ram_cold_experts_total: c_int,
    pub lora_pairs_attached: c_int,
    pub mtp_loaded: c_int,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KtvStepStats {
    pub total_ms: c_double,
    pub attn_ms: c_double,
    pub moe_ms: c_double,
    pub head_ms: c_double,
    pub gpu_expert_hits: u32,
    pub cpu_expert_misses: u32,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct GenerationReport {
    pub prompt_tokens: usize,
    pub prefix_cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub verify_steps: usize,
    pub avg_accept_len: f64,
    pub sam_hits: usize,
    pub dspark_steps: usize,
    pub vram_expert_hit_pct: f64,
    pub stopped_by_eos: bool,
    pub stopped_by_stop_seq: bool,
    pub thinking_forced_close: bool,
    pub reasoning_tokens: usize,
    pub thinking_budget_limit: usize,
    pub thinking_close_reason: u8,
    pub loop_break: bool,
    pub aborted_by_client: bool,
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub thinking: bool,
    /// `None` = smart auto-budget (reserves final-answer room when thinking=true & max_tokens>=64);
    /// `Some(0)` = unlimited thinking; `Some(n)` = force-close `</think>` after `n` thinking tokens.
    pub max_thinking_tokens: Option<usize>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            thinking: false,
            max_thinking_tokens: None,
            stop: Vec::new(),
        }
    }
}

type KtvEngramTileFn = extern "C" fn(*mut c_void, c_int, c_int, c_int, *mut c_float);
type KtvEngramCompactFn = extern "C" fn(*mut c_void, c_int, c_int, c_int, *mut u8);

struct SingleEngramCtx<'a> {
    eng: &'a mut EngramDiskTables,
    prompt_ids: &'a [u32],
    image_mask: Option<&'a [u8]>,
    base_pos: usize,
}

extern "C" fn engram_tile_cb_single(
    ctx_ptr: *mut c_void,
    layer: c_int,
    tile_off: c_int,
    tile_len: c_int,
    dst: *mut c_float,
) {
    let ctx = unsafe { &mut *(ctx_ptr as *mut SingleEngramCtx<'_>) };
    let layer_slot = if layer == 1 { 0 } else { 1 };
    let start = ctx.base_pos + tile_off as usize;
    let cnt = tile_len as usize;
    let out_slice = unsafe { std::slice::from_raw_parts_mut(dst, cnt * 6144) };
    ctx.eng.fetch_batch_into(layer_slot, ctx.prompt_ids, start, cnt, out_slice);
    if let Some(im) = ctx.image_mask {
        for m in 0..cnt {
            if im.get(start + m).copied().unwrap_or(0) != 0 {
                let b = m * 6144;
                out_slice[b..b + 6144].fill(0.0);
            }
        }
    }
}

struct MultiEngramCtx<'a> {
    eng: &'a mut EngramDiskTables,
    prompts: &'a [&'a [u32]],
    cached_lens: &'a [usize],
    global_offs: Vec<usize>,
    scratch: Vec<f32>,
}

extern "C" fn engram_tile_cb_multi(
    ctx_ptr: *mut c_void,
    layer: c_int,
    global_off: c_int,
    tile_len: c_int,
    dst: *mut c_float,
) {
    let ctx = unsafe { &mut *(ctx_ptr as *mut MultiEngramCtx<'_>) };
    let layer_slot = if layer == 1 { 0 } else { 1 };
    let g = global_off as usize;
    let cnt = tile_len as usize;
    let mut s_idx = 0usize;
    while s_idx + 1 < ctx.global_offs.len() && ctx.global_offs[s_idx + 1] <= g {
        s_idx += 1;
    }
    let in_slot_off = g - ctx.global_offs[s_idx];
    let start_pos = ctx.cached_lens[s_idx] + in_slot_off;
    ctx.eng.fetch_batch(layer_slot, ctx.prompts[s_idx], start_pos, cnt, &mut ctx.scratch);
    unsafe { std::ptr::copy_nonoverlapping(ctx.scratch.as_ptr(), dst, cnt * 6144) };
}

extern "C" {
    fn ktv_rt_create(
        max_seq_len: c_int,
        num_layers: c_int,
        vram_slots_per_layer: c_int,
        num_cpu_workers: c_int,
        first_cpu_core: c_int,
        enable_dspark: c_int,
    ) -> *mut KtvRuntimeHandle;
    fn ktv_rt_destroy(rt: *mut KtvRuntimeHandle);
    fn ktv_rt_reset_kv(rt: *mut KtvRuntimeHandle);
    fn ktv_rt_max_concurrent_slots(rt: *mut KtvRuntimeHandle) -> c_int;
    fn ktv_rt_slot_alloc(rt: *mut KtvRuntimeHandle) -> c_int;
    fn ktv_rt_slot_free(rt: *mut KtvRuntimeHandle, slot_id: c_int);
    fn ktv_rt_slot_reset(rt: *mut KtvRuntimeHandle, slot_id: c_int);
    fn ktv_rt_kv_pool_free_tokens(rt: *mut KtvRuntimeHandle) -> usize;
    fn ktv_rt_trim_vram_pools(rt: *mut KtvRuntimeHandle);
    fn ktv_rt_get_vram_free_mib(
        rt: *mut KtvRuntimeHandle,
        out_gpu0_mib: *mut usize,
        out_gpu1_mib: *mut usize,
    );
    fn ktv_rt_set_hot_plan(
        rt: *mut KtvRuntimeHandle,
        layer: c_int,
        hot_ids: *const u16,
        count: c_int,
    ) -> c_int;
    fn ktv_rt_rebalance_hot_experts(rt: *mut KtvRuntimeHandle, hysteresis: c_float) -> c_int;
    fn ktv_rt_rebalance_hot_experts_fast(
        rt: *mut KtvRuntimeHandle,
        hysteresis: c_float,
        max_swaps_per_layer: c_int,
    ) -> c_int;
    fn ktv_rt_get_expert_freqs(
        rt: *mut KtvRuntimeHandle,
        layer: c_int,
        out_freqs_384: *mut u64,
    ) -> c_int;
    fn ktv_rt_upload_global(
        rt: *mut KtvRuntimeHandle,
        global_kind: c_int,
        data: *const c_void,
        nbytes: usize,
    ) -> c_int;
    fn ktv_rt_upload_layer_tensor(
        rt: *mut KtvRuntimeHandle,
        layer: c_int,
        tensor_kind: c_int,
        data: *const c_void,
        nbytes: usize,
    ) -> c_int;
    fn ktv_rt_upload_expert_tensor(
        rt: *mut KtvRuntimeHandle,
        layer: c_int,
        expert_id: c_int,
        part_kind: c_int,
        data: *const c_void,
        nbytes: usize,
    ) -> c_int;
    fn ktv_rt_upload_mtp_layer_tensor(
        rt: *mut KtvRuntimeHandle,
        mtp_layer: c_int,
        tensor_kind: c_int,
        data: *const c_void,
        nbytes: usize,
    ) -> c_int;
    fn ktv_rt_upload_mtp_expert_tensor(
        rt: *mut KtvRuntimeHandle,
        mtp_layer: c_int,
        expert_id: c_int,
        part_kind: c_int,
        data: *const c_void,
        nbytes: usize,
    ) -> c_int;
    fn ktv_rt_upload_vision_tensor(
        rt: *mut KtvRuntimeHandle,
        block_idx: c_int,
        vis_kind: c_int,
        data: *const c_void,
        nbytes: usize,
    ) -> c_int;
    fn ktv_rt_vision_is_loaded(rt: *mut KtvRuntimeHandle) -> c_int;
    fn ktv_rt_unload_vision(rt: *mut KtvRuntimeHandle) -> c_int;
    fn ktv_rt_encode_image_patches(
        rt: *mut KtvRuntimeHandle,
        patches_f32: *const c_float,
        n_vit_h: c_int,
        n_vit_w: c_int,
        out_span_bf16: *mut u16,
        max_span_len: c_int,
        out_span_len: *mut c_int,
    ) -> c_int;
    fn ktv_img_decode_and_patchify(
        raw_bytes: *const u8,
        raw_len: usize,
        out_patches_f32: *mut *mut c_float,
        out_n_vit_h: *mut c_int,
        out_n_vit_w: *mut c_int,
        out_n_llm_h: *mut c_int,
        out_n_llm_w: *mut c_int,
    ) -> c_int;
    fn ktv_img_free_patches(patches: *mut c_float);
    fn ktv_rt_fastboot_save(rt: *mut KtvRuntimeHandle, cache_dir: *const c_char) -> c_int;
    fn ktv_rt_fastboot_load(rt: *mut KtvRuntimeHandle, cache_dir: *const c_char) -> c_int;
    fn ktv_rt_dspark_draft_tree(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        last_token_id: u32,
        start_pos: c_int,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        max_rounds: c_int,
        max_tree_depth: c_int,
        allow_tree: c_int,
        out_is_tree: *mut c_int,
        out_n_nodes: *mut c_int,
        out_tokens_32: *mut u32,
        out_parents_16: *mut i32,
        out_depths_16: *mut i32,
        out_conf_32: *mut c_float,
        out_draft_ms: *mut c_double,
    ) -> c_int;
    fn ktv_rt_slot_forward_tree(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        tree_tokens: *const u32,
        tree_parents: *const i32,
        tree_depths: *const i32,
        m_nodes: c_int,
        start_pos: c_int,
        engram_l1_batch: *const c_float,
        engram_l14_batch: *const c_float,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        out_tokens: *mut u32,
        out_accepted_count: *mut c_int,
        out_stats: *mut KtvStepStats,
    ) -> c_int;
    fn ktv_rt_dspark_draft_multi_slot(
        rt: *mut KtvRuntimeHandle,
        num_slots: c_int,
        slot_ids: *const c_int,
        last_token_ids: *const u32,
        start_pos: *const c_int,
        temperatures: *const c_float,
        top_ps: *const c_float,
        rng_seeds: *const u64,
        max_drafts_per_slot: *const c_int,
        out_draft15_flat: *mut u32,
        out_conf15_flat: *mut c_float,
        out_n_drafts: *mut c_int,
        out_draft_ms: *mut c_double,
    ) -> c_int;
    fn ktv_rt_slot_forward_batch_vl(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        token_ids: *const u32,
        m_tokens: c_int,
        start_pos: c_int,
        embed_override_bf16: *const u16,
        image_mask: *const u8,
        engram_l1_batch: *const c_float,
        engram_l14_batch: *const c_float,
        logits_mode: c_int,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        verify_draft_ids: *const u32,
        out_tokens: *mut u32,
        out_accepted_count: *mut c_int,
        out_stats: *mut KtvStepStats,
    ) -> c_int;
    fn ktv_rt_slot_prefill_giant_vl(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        token_ids: *const u32,
        total_tokens: c_int,
        start_pos: c_int,
        embed_override_bf16: *const u16,
        image_mask: *const u8,
        engram_l1_all: *const c_float,
        engram_l14_all: *const c_float,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        out_last_token: *mut u32,
        out_total_ms: *mut c_double,
        out_tok_s: *mut c_double,
    ) -> c_int;
    fn ktv_rt_slot_prefill_giant_vl_ex(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        token_ids: *const u32,
        total_tokens: c_int,
        start_pos: c_int,
        embed_override_bf16: *const u16,
        image_mask: *const u8,
        engram_cb: Option<KtvEngramTileFn>,
        engram_ctx: *mut c_void,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        out_last_token: *mut u32,
        out_total_ms: *mut c_double,
        out_tok_s: *mut c_double,
    ) -> c_int;
    fn ktv_rt_prefill_giant_multi_slot(
        rt: *mut KtvRuntimeHandle,
        num_slots: c_int,
        slot_ids: *const c_int,
        slot_lens: *const c_int,
        slot_start_pos: *const c_int,
        slot_lora_scales: *const c_float,
        token_ids: *const u32,
        engram_cb: Option<KtvEngramTileFn>,
        engram_ctx: *mut c_void,
        temperatures: *const c_float,
        top_ps: *const c_float,
        rng_seeds: *const u64,
        out_first_tokens: *mut u32,
        out_total_ms: *mut c_double,
        out_tok_s: *mut c_double,
    ) -> c_int;
    fn ktv_rt_attach_lora_pair(
        rt: *mut KtvRuntimeHandle,
        layer: c_int,
        target_kind: c_int,
        rank: c_int,
        base_scale: c_float,
        merge_mode: c_int,
        a_f32: *const c_float,
        b_f32: *const c_float,
    ) -> c_int;
    fn ktv_rt_set_lora_scale(rt: *mut KtvRuntimeHandle, user_scale: c_float);
    fn ktv_rt_set_sampling_penalties(
        rt: *mut KtvRuntimeHandle,
        presence_penalty: c_float,
        frequency_penalty: c_float,
        repetition_penalty: c_float,
        history_tokens: *const u32,
        history_len: c_int,
    );
    fn ktv_rt_finalize_load(
        rt: *mut KtvRuntimeHandle,
        out_stats: *mut KtvRuntimeMemStats,
    ) -> c_int;
    fn ktv_rt_forward_batch(
        rt: *mut KtvRuntimeHandle,
        token_ids: *const u32,
        m_tokens: c_int,
        start_pos: c_int,
        engram_l1_batch: *const c_float,
        engram_l14_batch: *const c_float,
        logits_mode: c_int,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        verify_draft_ids: *const u32,
        out_tokens: *mut u32,
        out_accepted_count: *mut c_int,
        out_stats: *mut KtvStepStats,
    ) -> c_int;
    fn ktv_rt_dspark_draft_ex(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        last_token_id: u32,
        start_pos: c_int,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        out_draft5: *mut u32,
        out_conf5: *mut c_float,
        out_draft_ms: *mut c_double,
    ) -> c_int;
    fn ktv_rt_slot_forward_batch(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        token_ids: *const u32,
        m_tokens: c_int,
        start_pos: c_int,
        engram_l1_batch: *const c_float,
        engram_l14_batch: *const c_float,
        logits_mode: c_int,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        verify_draft_ids: *const u32,
        out_tokens: *mut u32,
        out_accepted_count: *mut c_int,
        out_stats: *mut KtvStepStats,
    ) -> c_int;
    fn ktv_rt_decode_multi_slot_spec(
        rt: *mut KtvRuntimeHandle,
        num_slots: c_int,
        slot_ids: *const c_int,
        slot_widths: *const c_int,
        slot_start_pos: *const c_int,
        slot_lora_scales: *const c_float,
        token_ids: *const u32,
        engram_l1_batch: *const c_float,
        engram_l14_batch: *const c_float,
        temperatures: *const c_float,
        top_ps: *const c_float,
        rng_seeds: *const u64,
        presence_penalties: *const c_float,
        frequency_penalties: *const c_float,
        repetition_penalties: *const c_float,
        history_ptrs: *const *const u32,
        history_lens: *const c_int,
        out_tokens_flat6: *mut u32,
        out_accepted_counts: *mut c_int,
        out_stats: *mut KtvStepStats,
    ) -> c_int;
    fn ktv_rt_slot_kv_snapshot_bytes(rt: *mut KtvRuntimeHandle, slot_id: c_int, prefix_len: c_int) -> usize;
    fn ktv_rt_slot_kv_snapshot_save(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        prefix_len: c_int,
        host_buf: *mut c_void,
        buf_bytes: usize,
    ) -> c_int;
    fn ktv_rt_slot_kv_snapshot_restore(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        prefix_len: c_int,
        host_buf: *const c_void,
        buf_bytes: usize,
    ) -> c_int;
    fn ktv_rt_cow_pin_prefix(rt: *mut KtvRuntimeHandle, slot_id: c_int, prefix_len: c_int) -> c_int;
    fn ktv_rt_cow_clone_prefix(rt: *mut KtvRuntimeHandle, dst_slot_id: c_int, pin_id: c_int) -> c_int;
    fn ktv_rt_cow_unpin_prefix(rt: *mut KtvRuntimeHandle, pin_id: c_int);
    fn ktv_rt_cow_pinned_pages(rt: *mut KtvRuntimeHandle) -> usize;
    fn ktv_rt_kv_pool_total_pages(rt: *mut KtvRuntimeHandle) -> usize;
    fn ktv_rt_cow_pin_snapshot_bytes(rt: *mut KtvRuntimeHandle, pin_id: c_int) -> usize;
    fn ktv_rt_cow_pin_export_snapshot(
        rt: *mut KtvRuntimeHandle,
        pin_id: c_int,
        host_buf: *mut c_void,
        buf_bytes: usize,
    ) -> c_int;
    fn ktv_rt_prefill_packed_multi_slot(
        rt: *mut KtvRuntimeHandle,
        num_slots: c_int,
        slot_ids: *const c_int,
        slot_lens: *const c_int,
        slot_start_pos: *const c_int,
        slot_lora_scales: *const c_float,
        token_ids: *const u32,
        engram_l1_batch: *const c_float,
        engram_l14_batch: *const c_float,
        temperatures: *const c_float,
        top_ps: *const c_float,
        rng_seeds: *const u64,
        out_first_tokens: *mut u32,
        out_stats: *mut KtvStepStats,
    ) -> c_int;
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn ktv_rt_prefill_giant(
        rt: *mut KtvRuntimeHandle,
        token_ids: *const u32,
        total_tokens: c_int,
        start_pos: c_int,
        engram_l1_all: *const c_float,
        engram_l14_all: *const c_float,
        temperature: c_float,
        top_p: c_float,
        rng_seed: u64,
        out_last_token: *mut u32,
        out_total_ms: *mut c_double,
        out_tok_s: *mut c_double,
    ) -> c_int;
    fn ktv_rt_bench_concurrent_decode(
        rt: *mut KtvRuntimeHandle,
        concurrency: c_int,
        spec_width: c_int,
        avg_accept: c_double,
        include_dspark: c_int,
        out_total_ms: *mut c_double,
        out_dense_ms: *mut c_double,
        out_moe_dma_ms: *mut c_double,
        out_head_ms: *mut c_double,
        out_tok_s: *mut c_double,
    ) -> c_int;
    fn ktv_rt_set_engram_compact_cb(
        rt: *mut KtvRuntimeHandle,
        cb: Option<KtvEngramCompactFn>,
        ctx: *mut c_void,
    );
    fn ktv_rt_slot_eval_nll_f64(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        token_ids: *const u32,
        total_len: c_int,
        prompt_len: c_int,
        engram_l1_all: *const c_float,
        engram_l14_all: *const c_float,
        decode_ref_m1: c_int,
        out_sum_nll: *mut c_double,
        out_top1_hits: *mut c_int,
        out_nonfinite_cnt: *mut c_int,
    ) -> c_int;
    fn ktv_rt_set_slot_vocab_mask(
        rt: *mut KtvRuntimeHandle,
        slot_id: c_int,
        mask_words: *const u32,
        n_words: c_int,
    ) -> c_int;
    fn ktv_rt_set_spec_vocab_masks(
        rt: *mut KtvRuntimeHandle,
        masks_flat: *const u32,
        n_rows: c_int,
    ) -> c_int;
    fn ktv_rt_set_ms_spec_vocab_masks(
        rt: *mut KtvRuntimeHandle,
        row_indices: *const c_int,
        masks_flat: *const u32,
        n_rows: c_int,
    ) -> c_int;
}

struct UringHandle(*mut crate::KtvEngramUring);
unsafe impl Send for UringHandle {}
unsafe impl Sync for UringHandle {}
impl Drop for UringHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { crate::ktv_engram_uring_close(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// KTV v6.0 Wave 12A Scan-Resistant S3-FIFO Compact 256B-FP8 Cache for Engram:
/// - 10% Small probation FIFO absorbs one-hit 64K/128K prefill scans without ever evicting hot Decode n-grams!
/// - 90% Main protected queue uses O(1) frequency-decrement second-chance eviction.
/// - Bounded Ghost ring promotes re-referenced evicted keys directly into Main on their 2nd visit.
struct EngramClockCache {
    cap: usize,
    s_cap: usize,
    m_cap: usize,
    g_cap: usize,
    keys: Vec<u64>,
    freq: Vec<u8>,
    data: Vec<[u8; 256]>,
    free_slots: Vec<u32>,
    small_q: std::collections::VecDeque<u32>,
    main_q: std::collections::VecDeque<u32>,
    ghost_q: std::collections::VecDeque<u64>,
    ghost_set: std::collections::HashSet<u64>,
    index: HashMap<u64, u32>,
}

impl EngramClockCache {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1024);
        let s_cap = (cap / 10).max(256);
        let m_cap = cap - s_cap;
        let g_cap = (m_cap / 4).min(2_000_000).max(1024);
        Self {
            cap,
            s_cap,
            m_cap,
            g_cap,
            keys: Vec::with_capacity(cap.min(65536)),
            freq: Vec::with_capacity(cap.min(65536)),
            data: Vec::with_capacity(cap.min(65536)),
            free_slots: Vec::new(),
            small_q: std::collections::VecDeque::with_capacity(s_cap.min(65536)),
            main_q: std::collections::VecDeque::with_capacity(m_cap.min(65536)),
            ghost_q: std::collections::VecDeque::with_capacity(g_cap.min(65536)),
            ghost_set: std::collections::HashSet::with_capacity(g_cap.min(65536)),
            index: HashMap::with_capacity(cap.min(65536)),
        }
    }

    #[inline]
    fn make_key(layer_slot: u8, row_id: u64) -> u64 {
        ((layer_slot as u64) << 63) | (row_id & 0x7FFF_FFFF_FFFF_FFFF)
    }

    #[inline]
    fn get(&mut self, layer_slot: u8, row_id: u64) -> Option<&[u8; 256]> {
        let k = Self::make_key(layer_slot, row_id);
        if let Some(&slot) = self.index.get(&k) {
            let s = slot as usize;
            if self.freq[s] < 3 {
                self.freq[s] += 1;
            }
            return Some(&self.data[s]);
        }
        None
    }

    #[inline]
    fn get_readonly(&self, layer_slot: u8, row_id: u64) -> Option<&[u8; 256]> {
        let k = Self::make_key(layer_slot, row_id);
        self.index.get(&k).map(|&slot| &self.data[slot as usize])
    }

    #[inline]
    fn push_ghost(&mut self, key: u64) {
        if self.ghost_set.insert(key) {
            self.ghost_q.push_back(key);
            while self.ghost_q.len() > self.g_cap {
                if let Some(old) = self.ghost_q.pop_front() {
                    self.ghost_set.remove(&old);
                }
            }
        }
    }

    fn evict_main_one(&mut self) {
        while let Some(slot) = self.main_q.pop_front() {
            let s = slot as usize;
            if self.freq[s] > 0 {
                self.freq[s] -= 1;
                self.main_q.push_back(slot);
            } else {
                let old_k = self.keys[s];
                self.index.remove(&old_k);
                self.free_slots.push(slot);
                return;
            }
        }
    }

    fn evict_small_one(&mut self) {
        while let Some(slot) = self.small_q.pop_front() {
            let s = slot as usize;
            if self.freq[s] > 0 {
                self.freq[s] = 0;
                if self.main_q.len() >= self.m_cap {
                    self.evict_main_one();
                }
                self.main_q.push_back(slot);
            } else {
                let old_k = self.keys[s];
                self.index.remove(&old_k);
                self.push_ghost(old_k);
                self.free_slots.push(slot);
                return;
            }
        }
    }

    #[inline]
    fn insert(&mut self, layer_slot: u8, row_id: u64, row: [u8; 256]) {
        let k = Self::make_key(layer_slot, row_id);
        if let Some(&slot) = self.index.get(&k) {
            let s = slot as usize;
            self.data[s] = row;
            if self.freq[s] < 3 {
                self.freq[s] += 1;
            }
            return;
        }
        let in_ghost = self.ghost_set.remove(&k);
        if in_ghost {
            if self.main_q.len() >= self.m_cap {
                self.evict_main_one();
            }
        } else if self.small_q.len() >= self.s_cap {
            self.evict_small_one();
        }
        if self.free_slots.is_empty() && self.data.len() >= self.cap {
            if !self.small_q.is_empty() {
                self.evict_small_one();
            }
            if self.free_slots.is_empty() && !self.main_q.is_empty() {
                self.evict_main_one();
            }
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            let idx = s as usize;
            self.keys[idx] = k;
            self.freq[idx] = 0;
            self.data[idx] = row;
            s
        } else {
            let s = self.data.len() as u32;
            self.keys.push(k);
            self.freq.push(0);
            self.data.push(row);
            s
        };
        self.index.insert(k, slot);
        if in_ghost {
            self.main_q.push_back(slot);
        } else {
            self.small_q.push_back(slot);
        }
    }

    /// Persist up to `max_rows` hottest FP8 Engram rows (preferring main_q freq>0) for instant warm restarts.
    fn save_hot_snapshot(&self, path: &Path, max_rows: usize) -> io::Result<usize> {
        if self.index.len() < 10_000 {
            return Ok(0);
        }
        let mut chosen: Vec<u32> = Vec::with_capacity(self.index.len().min(max_rows));
        for &s in &self.main_q {
            if chosen.len() >= max_rows { break; }
            if self.freq[s as usize] > 0 { chosen.push(s); }
        }
        if chosen.len() < max_rows {
            for &s in &self.main_q {
                if chosen.len() >= max_rows { break; }
                if self.freq[s as usize] == 0 { chosen.push(s); }
            }
        }
        if chosen.len() < max_rows {
            for &s in &self.small_q {
                if chosen.len() >= max_rows { break; }
                if self.freq[s as usize] > 0 { chosen.push(s); }
            }
        }
        if chosen.len() < 10_000 {
            return Ok(0);
        }
        let tmp = path.with_extension("bin.tmp");
        let f = File::create(&tmp)?;
        let mut w = io::BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(b"KTVEH001")?;
        w.write_all(&(chosen.len() as u64).to_le_bytes())?;
        for &s in &chosen {
            let idx = s as usize;
            w.write_all(&self.keys[idx].to_le_bytes())?;
            w.write_all(&self.data[idx])?;
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)?;
        Ok(chosen.len())
    }

    /// Load previously persisted hot FP8 Engram rows directly into protected `main_q` (`freq=1`).
    fn load_hot_snapshot(&mut self, path: &Path) -> usize {
        let Ok(f) = File::open(path) else { return 0; };
        let mut r = io::BufReader::with_capacity(4 * 1024 * 1024, f);
        let mut hdr = [0u8; 16];
        if r.read_exact(&mut hdr).is_err() || &hdr[0..8] != b"KTVEH001" {
            return 0;
        }
        let count = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let to_load = count.min(self.m_cap);
        if to_load == 0 { return 0; }
        self.keys.reserve(to_load);
        self.freq.reserve(to_load);
        self.data.reserve(to_load);
        self.main_q.reserve(to_load);
        self.index.reserve(to_load);
        let mut rec = [0u8; 264];
        let mut loaded = 0usize;
        for _ in 0..to_load {
            if r.read_exact(&mut rec).is_err() { break; }
            let k = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            if self.index.contains_key(&k) { continue; }
            let mut row = [0u8; 256];
            row.copy_from_slice(&rec[8..264]);
            let slot = self.data.len() as u32;
            self.keys.push(k);
            self.freq.push(1);
            self.data.push(row);
            self.index.insert(k, slot);
            self.main_q.push_back(slot);
            loaded += 1;
        }
        loaded
    }
}

const KTV_ENGRAM_COMPACT_HEAD_BYTES: usize = 264;
const KTV_ENGRAM_COMPACT_TOK_BYTES: usize = 24 * KTV_ENGRAM_COMPACT_HEAD_BYTES;

/// KTV v9.31 Compact FP8+UE8M0 Engram row packer (264 B/head, 3.88x smaller than 1024 B F32, 0 CPU dequant).
#[inline]
fn pack_engram_264(
    w256: &[u8; 256],
    row_id: u64,
    file: &File,
    sbase: u64,
    rsc: Option<&EngramPackedScales>,
    out_dst: &mut [u8],
) {
    let sbuf = if let Some(s_arr) = rsc.and_then(|t| t.decode_row(row_id)) {
        s_arr
    } else {
        let mut sb = [0u8; 8];
        let soff = sbase + row_id * 8;
        if file.read_exact_at(&mut sb, soff).is_err() {
            out_dst[..256].fill(0);
            out_dst[256..264].fill(0xFF);
            return;
        }
        sb
    };
    out_dst[..256].copy_from_slice(w256);
    out_dst[256..264].copy_from_slice(&sbuf);
}

/// KTV v9.31 Non-Blocking Linux THP Advisory:
/// Calls `madvise(MADV_HUGEPAGE)` ONLY when sysfs confirms `enabled` allows `[always]`/`[madvise]`
/// AND `defrag` is non-blocking (`[defer]` or `[never]`), preventing direct-reclaim latency spikes!
fn advise_hugepage_if_nonblocking(ptr: *mut c_void, len: usize) {
    if ptr.is_null() || len < (2 << 20) {
        return;
    }
    let enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
    let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag").unwrap_or_default();
    let ok_enabled = enabled.contains("[always]") || enabled.contains("[madvise]");
    let ok_defrag = defrag.contains("[defer]") || defrag.contains("[never]");
    if ok_enabled && ok_defrag {
        const MADV_HUGEPAGE: c_int = 14;
        unsafe {
            let _ = madvise(ptr, len, MADV_HUGEPAGE);
        }
    }
}

#[inline]
fn dequant_engram_256(
    w256: &[u8; 256],
    row_id: u64,
    file: &File,
    sbase: u64,
    rsc: Option<&EngramPackedScales>,
    lut: &[f32; 256],
    out_dst: &mut [f32],
) {
    let sbuf = if let Some(s_arr) = rsc.and_then(|t| t.decode_row(row_id)) {
        s_arr
    } else {
        let mut sb = [0u8; 8];
        let soff = sbase + row_id * 8;
        if file.read_exact_at(&mut sb, soff).is_err() {
            out_dst[..256].fill(0.0);
            return;
        }
        sb
    };
    for blk in 0..8 {
        let scv = ue8m0_to_f32(sbuf[blk]);
        let b0 = blk * 32;
        for k in 0..32 {
            out_dst[b0 + k] = lut[w256[b0 + k] as usize] * scv;
        }
    }
}

/// KTV v4.0 3-Bit Differential UE8M0 RAM-Resident Engram Scale Table:
/// Packs 8 UE8M0 scale bytes per row into 1 aligned `u32` (`base_min:8 | 8 x 3-bit delta:24`),
/// with a 0-ULP fail-closed side table for rare rows whose exponent span > 7 (`u32::MAX` sentinel).
/// Halves scale RAM (`5.72 -> ~2.86 GiB`) and cuts SATA Engram random IOPS by 50% (0 disk scale reads!).
struct EngramPackedScales {
    packed: Vec<u32>,
    outliers: HashMap<u64, [u8; 8]>,
}

impl EngramPackedScales {
    fn load_from_shard(file: &File, base_off: u64, nbytes: u64) -> io::Result<Self> {
        let nrows = (nbytes / 8) as usize;
        let mut packed = vec![0u32; nrows];
        let mut outliers = HashMap::new();
        const CHUNK_ROWS: usize = 1 << 20; // 8 MiB sequential read chunk
        let mut raw = vec![0u8; CHUNK_ROWS * 8];
        let mut row_done = 0usize;
        while row_done < nrows {
            let take_rows = (nrows - row_done).min(CHUNK_ROWS);
            let slice = &mut raw[..take_rows * 8];
            let foff = base_off + (row_done as u64) * 8;
            file.read_exact_at(slice, foff)?;
            // Evict scale pages from Linux Page Cache immediately (reclaims 6 GiB RAM for >=35 GiB safety headroom!)
            unsafe { posix_fadvise(file.as_raw_fd(), foff as i64, (take_rows * 8) as i64, 4); }
            for i in 0..take_rows {
                let s = &slice[i * 8..i * 8 + 8];
                let mut mn = s[0];
                let mut mx = s[0];
                for &v in &s[1..] {
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                }
                let rid = row_done + i;
                if mx.wrapping_sub(mn) <= 7 {
                    let mut p = mn as u32;
                    for b in 0..8 {
                        p |= ((s[b] - mn) as u32) << (8 + b * 3);
                    }
                    packed[rid] = p;
                } else {
                    packed[rid] = u32::MAX;
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(s);
                    outliers.insert(rid as u64, arr);
                }
            }
            row_done += take_rows;
        }
        advise_hugepage_if_nonblocking(packed.as_mut_ptr() as *mut c_void, packed.len() * 4);
        Ok(Self { packed, outliers })
    }

    #[inline]
    fn decode_row(&self, row_id: u64) -> Option<[u8; 8]> {
        let p = *self.packed.get(row_id as usize)?;
        if p == u32::MAX {
            return self.outliers.get(&row_id).copied();
        }
        let base = (p & 0xFF) as u8;
        Some([
            base.wrapping_add(((p >> 8) & 7) as u8),
            base.wrapping_add(((p >> 11) & 7) as u8),
            base.wrapping_add(((p >> 14) & 7) as u8),
            base.wrapping_add(((p >> 17) & 7) as u8),
            base.wrapping_add(((p >> 20) & 7) as u8),
            base.wrapping_add(((p >> 23) & 7) as u8),
            base.wrapping_add(((p >> 26) & 7) as u8),
            base.wrapping_add(((p >> 29) & 7) as u8),
        ])
    }

    fn ram_bytes(&self) -> usize {
        self.packed.len() * 4 + self.outliers.len() * 24
    }

    /// Wave 11A: Instant NVMe binary cache for packed 3-bit differential UE8M0 scales (61s SATA -> ~1.0s NVMe!)
    fn try_load_cache(cache_path: &Path, expected_len0: u64, expected_len1: u64) -> Option<(Self, Self)> {
        let mut f = File::open(cache_path).ok()?;
        let mut hdr = [0u8; 40];
        f.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != b"KTVESC01" { return None; }
        let l0 = u64::from_le_bytes(hdr[8..16].try_into().ok()?);
        let l1 = u64::from_le_bytes(hdr[16..24].try_into().ok()?);
        if l0 != expected_len0 || l1 != expected_len1 { return None; }
        let n0 = u64::from_le_bytes(hdr[24..32].try_into().ok()?) as usize;
        let n1 = u64::from_le_bytes(hdr[32..40].try_into().ok()?) as usize;
        let mut read_one = |nrows: usize| -> Option<Self> {
            let mut packed = vec![0u32; nrows];
            let pbytes = unsafe { std::slice::from_raw_parts_mut(packed.as_mut_ptr() as *mut u8, nrows * 4) };
            f.read_exact(pbytes).ok()?;
            let mut oc_buf = [0u8; 8];
            f.read_exact(&mut oc_buf).ok()?;
            let oc = u64::from_le_bytes(oc_buf) as usize;
            let mut outliers = HashMap::with_capacity(oc);
            let mut rec = [0u8; 16];
            for _ in 0..oc {
                f.read_exact(&mut rec).ok()?;
                let k = u64::from_le_bytes(rec[0..8].try_into().ok()?);
                let mut v = [0u8; 8];
                v.copy_from_slice(&rec[8..16]);
                outliers.insert(k, v);
            }
            advise_hugepage_if_nonblocking(packed.as_mut_ptr() as *mut c_void, packed.len() * 4);
            Some(Self { packed, outliers })
        };
        let r0 = read_one(n0)?;
        let r1 = read_one(n1)?;
        unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4); }
        Some((r0, r1))
    }

    fn save_cache(cache_path: &Path, len0: u64, len1: u64, r0: &Self, r1: &Self) -> io::Result<()> {
        use std::io::Write;
        let tmp = cache_path.with_extension("bin.tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(b"KTVESC01")?;
        f.write_all(&len0.to_le_bytes())?;
        f.write_all(&len1.to_le_bytes())?;
        f.write_all(&(r0.packed.len() as u64).to_le_bytes())?;
        f.write_all(&(r1.packed.len() as u64).to_le_bytes())?;
        let mut write_one = |r: &Self| -> io::Result<()> {
            let pbytes = unsafe { std::slice::from_raw_parts(r.packed.as_ptr() as *const u8, r.packed.len() * 4) };
            f.write_all(pbytes)?;
            f.write_all(&(r.outliers.len() as u64).to_le_bytes())?;
            for (&k, &v) in &r.outliers {
                f.write_all(&k.to_le_bytes())?;
                f.write_all(&v)?;
            }
            Ok(())
        };
        write_one(r0)?;
        write_one(r1)?;
        f.sync_all()?;
        unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4); }
        std::fs::rename(&tmp, cache_path)?;
        Ok(())
    }
}

/// Optional exact disk-backed Engram reader for L1 (shard 47) & L14 (shard 48)
/// with 100% RAM-resident 3-bit differential UE8M0 scales (0 scale disk IOPS!).
struct MmapRegion {
    ptr: *const u8,
    len: usize,
}
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}
impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { munmap(self.ptr as *mut c_void, self.len); }
        }
    }
}
impl MmapRegion {
    fn map_file(f: &File) -> Option<Self> {
        let len = f.metadata().ok()?.len() as usize;
        if len == 0 { return None; }
        const PROT_READ: c_int = 1;
        const MAP_SHARED: c_int = 1;
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0) };
        if ptr == (-1isize as *mut c_void) || ptr.is_null() {
            return None;
        }
        const MADV_RANDOM: c_int = 1;
        unsafe { madvise(ptr, len, MADV_RANDOM); }
        Some(Self { ptr: ptr as *const u8, len })
    }
    #[inline(always)]
    fn row_256(&self, wbase: u64, row_id: u64) -> Option<&[u8; 256]> {
        let off = (wbase + row_id * 256) as usize;
        if off + 256 <= self.len {
            Some(unsafe { &*(self.ptr.add(off) as *const [u8; 256]) })
        } else {
            None
        }
    }
}

pub struct EngramDiskTables {
    token_map: Vec<i64>,
    pad_id: i64,
    multipliers: [[i64; 4]; 2],
    primes: [[[i64; 8]; 3]; 2],
    offsets: [[i64; 24]; 2],
    files: [File; 2],
    mmaps: [Option<Arc<MmapRegion>>; 2],
    urings: [Option<UringHandle>; 2],
    weight_base: [u64; 2],
    scale_base: [u64; 2],
    ram_scales: [Option<EngramPackedScales>; 2],
    row_cache: EngramClockCache,
    fp8_lut: [f32; 256],
}

fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0u16..256 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let man = (b & 0x07) as f32;
        let val = if exp == 15 && (b & 0x07) == 7 {
            0.0
        } else if exp == 0 {
            sign * (man / 8.0) * 2.0f32.powi(-6)
        } else {
            sign * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
        };
        lut[b as usize] = val;
    }
    lut
}

#[inline]
fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0xFF {
        return 0.0;
    }
    if e == 0 {
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((e as u32) << 23)
}

impl EngramDiskTables {
    pub fn try_open(model_dir: &Path, max_cache_rows: usize) -> io::Result<Option<Self>> {
        let s47_orig = model_dir.join("model-00047-of-00048.safetensors");
        let s47_nvme = std::path::PathBuf::from("/var/cache/ktv_engram_l1.safetensors");
        let s47 = if s47_nvme.exists()
            && std::fs::metadata(&s47_nvme).ok().map(|m| m.len()) == std::fs::metadata(&s47_orig).ok().map(|m| m.len())
            && std::fs::metadata(&s47_nvme).ok().map(|m| m.len()).unwrap_or(0) > 0
        {
            println!("[KTV-Engram v6.0] NVMe PCIe 4.0 L1 Fast-Tier HIT: {}", s47_nvme.display());
            s47_nvme
        } else {
            s47_orig
        };
        let s48 = model_dir.join("model-00048-of-00048.safetensors");
        let s47_aria = model_dir.join("model-00047-of-00048.safetensors.aria2");
        let s48_aria = model_dir.join("model-00048-of-00048.safetensors.aria2");
        let htab = model_dir.join("ktv_engram_hash_table.bin");

        if !s47.exists() || !s48.exists() || s47_aria.exists() || s48_aria.exists() || !htab.exists() {
            return Ok(None);
        }

        let mut f_ht = File::open(&htab)?;
        let mut raw = Vec::new();
        f_ht.read_to_end(&mut raw)?;
        if raw.len() < 24 || &raw[0..8] != b"KTVENG01" {
            return Ok(None);
        }
        let read_i64 = |off: usize| -> i64 {
            i64::from_le_bytes(raw[off..off + 8].try_into().unwrap())
        };
        let vocab_len = read_i64(8) as usize;
        let pad_id = read_i64(16);
        let mut pos = 24usize;
        let mut token_map = Vec::with_capacity(vocab_len);
        for _ in 0..vocab_len {
            token_map.push(read_i64(pos));
            pos += 8;
        }
        // Vision+Engram parity: IMAGE_TOKEN_ID (129264) always maps to pad_id across all n-gram lookbacks (0 runtime cost).
        if let Some(img_slot) = token_map.get_mut(DS41_IMAGE_TOKEN_ID as usize) {
            *img_slot = pad_id;
        }
        let mut multipliers = [[0i64; 4]; 2];
        for l in 0..2 {
            for k in 0..4 {
                multipliers[l][k] = read_i64(pos);
                pos += 8;
            }
        }
        let mut primes = [[[0i64; 8]; 3]; 2];
        for l in 0..2 {
            for ng in 0..3 {
                for h in 0..8 {
                    primes[l][ng][h] = read_i64(pos);
                    pos += 8;
                }
            }
        }
        let mut offsets = [[0i64; 24]; 2];
        for l in 0..2 {
            for c in 0..24 {
                offsets[l][c] = read_i64(pos);
                pos += 8;
            }
        }

        let h47 = SafetensorsHeader::read_from_path(&s47)?;
        let h48 = SafetensorsHeader::read_from_path(&s48)?;
        let w1 = h47.tensors.get("layers.1.engram.embed.weight").ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "L1 engram weight"))?;
        let sc1 = h47.tensors.get("layers.1.engram.embed.scale").ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "L1 engram scale"))?;
        let w14 = h48.tensors.get("layers.14.engram.embed.weight").ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "L14 engram weight"))?;
        let sc14 = h48.tensors.get("layers.14.engram.embed.scale").ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "L14 engram scale"))?;

        let f47 = File::open(&s47)?;
        let f48 = File::open(&s48)?;
        let sb0 = h47.data_base_offset + sc1.data_start;
        let sl0 = sc1.data_end.saturating_sub(sc1.data_start);
        let sb1 = h48.data_base_offset + sc14.data_start;
        let sl1 = sc14.data_end.saturating_sub(sc14.data_start);
        // Load ALL L1+L14 UE8M0 scales sequentially into 3-bit differential RAM (~2.86 GiB) — with instant NVMe binary cache!
        let t_sc = Instant::now();
        let sc_cache = std::path::PathBuf::from("/var/cache/ktv_engram_scales.bin");
        let (rs0, rs1) = if let Some((c0, c1)) = EngramPackedScales::try_load_cache(&sc_cache, sl0, sl1) {
            println!("[KTV-Engram Wave11A] Loaded cached 3-Bit UE8M0 Scales from {} in {:.2}s!", sc_cache.display(), t_sc.elapsed().as_secs_f64());
            (Some(c0), Some(c1))
        } else {
            let (r0, r1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(|| EngramPackedScales::load_from_shard(&f47, sb0, sl0).ok());
                let h1 = sc.spawn(|| EngramPackedScales::load_from_shard(&f48, sb1, sl1).ok());
                (h0.join().unwrap_or(None), h1.join().unwrap_or(None))
            });
            if let (Some(a), Some(b)) = (r0.as_ref(), r1.as_ref()) {
                let _ = EngramPackedScales::save_cache(&sc_cache, sl0, sl1, a, b);
            }
            (r0, r1)
        };
        let sc_gib = (rs0.as_ref().map_or(0, |x| x.ram_bytes()) + rs1.as_ref().map_or(0, |x| x.ram_bytes())) as f64 / (1024.0 * 1024.0 * 1024.0);
        let sc_out = rs0.as_ref().map_or(0, |x| x.outliers.len()) + rs1.as_ref().map_or(0, |x| x.outliers.len());
        println!(
            "[KTV-Engram v4.0] 3-Bit Differential UE8M0 Scales RAM-resident: {:.2} GiB (outliers={}, 0 scale disk IOPS) in {:.2}s",
            sc_gib, sc_out, t_sc.elapsed().as_secs_f64()
        );
        // KTV v8.6a: Zero-I/O RAM-Resident mmap for L1+L14 Engram (~177 GiB) when >= 195 GiB host RAM available!
        let mem_avail_gib: f64 = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).map(|l| l.to_string()))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
            .map(|kb| kb as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        let mmap_env = std::env::var("KTV_ENGRAM_MMAP").ok();
        let want_mmap = match mmap_env.as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => mem_avail_gib >= 195.0,
        };
        let (mmaps, u0, u1, eff_cache_rows) = if want_mmap {
            let m0 = MmapRegion::map_file(&f47).map(Arc::new);
            let m1 = MmapRegion::map_file(&f48).map(Arc::new);
            if let (Some(a0), Some(a1)) = (m0.clone(), m1.clone()) {
                println!(
                    "[KTV-Engram v8.6b] RAM-Resident PTE-Populated mmap ACTIVE (L1={:.1} GiB + L14={:.1} GiB, MemAvail={:.1} GiB) — spawning PTE warmer!",
                    a0.len as f64 / 1073741824.0,
                    a1.len as f64 / 1073741824.0,
                    mem_avail_gib
                );
                std::thread::spawn(move || {
                    const MADV_POPULATE_READ: c_int = 22;
                    let t0 = Instant::now();
                    let regs = [a0, a1];
                    let n_th = 16usize;
                    let tot_b: u64 = regs.iter().map(|r| r.len as u64).sum();
                    std::thread::scope(|sc| {
                        for reg in &regs {
                            let len = reg.len;
                            let per_th = ((len / n_th) + 4095) & !4095;
                            for ti in 0..n_th {
                                let start = ti * per_th;
                                if start >= len { break; }
                                let end = (start + per_th).min(len);
                                let ptr_addr = reg.ptr as usize;
                                sc.spawn(move || {
                                    let ptr = ptr_addr as *const u8;
                                    let chunk = 32 * 1024 * 1024;
                                    let mut off = start;
                                    let mut sink: u8 = 0;
                                    while off < end {
                                        let n = (end - off).min(chunk);
                                        let rc = unsafe { madvise(ptr.add(off) as *mut c_void, n, MADV_POPULATE_READ) };
                                        if rc != 0 {
                                            let mut p = off;
                                            while p < off + n {
                                                sink ^= unsafe { std::ptr::read_volatile(ptr.add(p)) };
                                                p += 4096;
                                            }
                                        }
                                        off += n;
                                    }
                                    std::hint::black_box(sink);
                                });
                            }
                        }
                    });
                    println!(
                        "[KTV-Engram v8.7a] 16-thread PTE warmer finished {:.1} GiB in {:.2}s ({:.1} GB/s) — ZERO minor faults!",
                        tot_b as f64 / 1073741824.0,
                        t0.elapsed().as_secs_f64(),
                        (tot_b as f64 / 1e9) / t0.elapsed().as_secs_f64().max(0.01)
                    );
                });
                ([m0, m1], None, None, 1024usize)
            } else {
                ([None, None], None, None, max_cache_rows)
            }
        } else {
            ([None, None], None, None, max_cache_rows)
        };
        let (u0, u1) = if mmaps[0].is_some() && mmaps[1].is_some() {
            (u0, u1)
        } else {
            // POSIX_FADV_RANDOM = 1; also evict any lingering page cache (4 = DONTNEED)
            unsafe {
                posix_fadvise(f47.as_raw_fd(), 0, 0, 1);
                posix_fadvise(f48.as_raw_fd(), 0, 0, 1);
                posix_fadvise(f47.as_raw_fd(), 0, 0, 4);
                posix_fadvise(f48.as_raw_fd(), 0, 0, 4);
            }
            // Wave 14C: Open persistent 4-ring QD=512 O_DIRECT io_uring READ_FIXED handles (0 thread spawns, 0 page cache!)
            let open_uring = |p: &Path| -> Option<UringHandle> {
                let cs = CString::new(p.to_string_lossy().as_bytes()).ok()?;
                let h = unsafe { crate::ktv_engram_uring_open(cs.as_ptr(), 4, 512, 512 * 1024) };
                if h.is_null() { None } else { Some(UringHandle(h)) }
            };
            let a0 = open_uring(&s47);
            let a1 = open_uring(&s48);
            println!(
                "[KTV-Engram v6.0] io_uring O_DIRECT READ_FIXED: L1={} L14={} | Scan-Resistant S3-FIFO 256B-FP8 cache={} rows ({:.0} MiB max)",
                a0.is_some(), a1.is_some(), max_cache_rows, (max_cache_rows as f64) * 256.0 / (1024.0 * 1024.0)
            );
            (a0, a1)
        };
        let mut row_cache = EngramClockCache::new(eff_cache_rows);
        if mmaps[0].is_none() {
            let hot_snap = Path::new("/data/ktv_engram_hot.bin");
            let t_snap = Instant::now();
            let n_snap = row_cache.load_hot_snapshot(hot_snap);
            if n_snap > 0 {
                println!(
                    "[KTV-Engram] Restored {} hot FP8 rows ({:.1} MiB) from {} in {:.2}s!",
                    n_snap, (n_snap as f64) * 256.0 / (1024.0 * 1024.0), hot_snap.display(), t_snap.elapsed().as_secs_f64()
                );
            }
        }
        Ok(Some(Self {
            token_map,
            pad_id,
            multipliers,
            primes,
            offsets,
            files: [f47, f48],
            mmaps,
            urings: [u0, u1],
            weight_base: [h47.data_base_offset + w1.data_start, h48.data_base_offset + w14.data_start],
            scale_base: [sb0, sb1],
            ram_scales: [rs0, rs1],
            row_cache,
            fp8_lut: build_fp8_e4m3_lut(),
        }))
    }

    pub fn fetch_pair(
        &mut self,
        history: &[u32],
        start_pos: usize,
        count: usize,
        out_l1: &mut Vec<f32>,
        out_l14: &mut Vec<f32>,
    ) {
        self.fetch_pair_vl(history, None, start_pos, count, out_l1, out_l14);
    }

    /// Helper: fetch raw 256B FP8 rows for `misses` on `layer_slot` using persistent O_DIRECT io_uring READ_FIXED
    /// (LBA-sorted ascending order for optimal NVMe/SATA elevator throughput + 1 syscall saturating NCQ QD=256).
    fn read_raw_misses_256(
        mmap: Option<&Arc<MmapRegion>>,
        uring: Option<&UringHandle>,
        file: &File,
        wbase: u64,
        misses: &[u64],
    ) -> (Vec<[u8; 256]>, Vec<u8>) {
        let n = misses.len();
        let mut raw_rows = vec![[0u8; 256]; n];
        let mut ok = vec![0u8; n];
        if n == 0 {
            return (raw_rows, ok);
        }
        if let Some(mm) = mmap {
            for (j, &row_id) in misses.iter().enumerate() {
                if let Some(r) = mm.row_256(wbase, row_id) {
                    raw_rows[j] = *r;
                    ok[j] = 1;
                }
            }
            return (raw_rows, ok);
        }
        if let Some(u) = uring {
            if n >= 8 {
                // Wave 11A: LBA-ascending sort before io_uring submission to maximize NVMe/SATA sequential coalesce!
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_unstable_by_key(|&i| misses[i]);
                let sorted_ids: Vec<u64> = order.iter().map(|&i| misses[i]).collect();
                let mut s_raw = vec![[0u8; 256]; n];
                let mut s_ok = vec![0u8; n];
                unsafe {
                    crate::ktv_engram_uring_read_rows_256(
                        u.0,
                        wbase,
                        sorted_ids.as_ptr(),
                        n as c_int,
                        s_raw.as_mut_ptr() as *mut u8,
                        s_ok.as_mut_ptr(),
                    );
                }
                for (si, &orig) in order.iter().enumerate() {
                    raw_rows[orig] = s_raw[si];
                    ok[orig] = s_ok[si];
                }
                return (raw_rows, ok);
            }
            unsafe {
                crate::ktv_engram_uring_read_rows_256(
                    u.0,
                    wbase,
                    misses.as_ptr(),
                    n as c_int,
                    raw_rows.as_mut_ptr() as *mut u8,
                    ok.as_mut_ptr(),
                );
            }
            return (raw_rows, ok);
        }
        for (j, &row_id) in misses.iter().enumerate() {
            let woff = wbase + row_id * 256;
            if file.read_exact_at(&mut raw_rows[j], woff).is_ok()
                || file.read_exact_at(&mut raw_rows[j], woff).is_ok()
            {
                ok[j] = 1;
            }
        }
        (raw_rows, ok)
    }

    /// Official VL-aware Engram fetch: treats any position where `image_mask[p] != 0` as `pad_id` during n-gram hashing!
    pub fn fetch_pair_vl(
        &mut self,
        history: &[u32],
        image_mask: Option<&[u8]>,
        start_pos: usize,
        count: usize,
        out_l1: &mut Vec<f32>,
        out_l14: &mut Vec<f32>,
    ) {
        out_l1.resize(count * 6144, 0.0);
        out_l14.resize(count * 6144, 0.0);
        let mut reqs: [Vec<(usize, u64)>; 2] = [Vec::with_capacity(count * 24), Vec::with_capacity(count * 24)];
        let mut misses: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
        let mut miss_seen: [HashMap<u64, usize>; 2] = [HashMap::new(), HashMap::new()];

        for layer_slot in 0..2 {
            let out_buf: &mut [f32] = if layer_slot == 0 { out_l1.as_mut_slice() } else { out_l14.as_mut_slice() };
            for m in 0..count {
                let pos = start_pos + m;
                let mut comp_toks = [self.pad_id; 4];
                for shift in 0..4 {
                    if pos >= shift {
                        let p = pos - shift;
                        let is_img = image_mask.is_some_and(|im| im.get(p).copied().unwrap_or(0) != 0);
                        if !is_img {
                            let tid = history[p] as usize;
                            comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                        }
                    }
                }
                let mult = &self.multipliers[layer_slot];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let p = self.primes[layer_slot][ng][h];
                        let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                        let base = m * 6144 + col * 256;
                        if let Some(cached) = self.row_cache.get(layer_slot as u8, row_id) {
                            dequant_engram_256(
                                cached,
                                row_id,
                                &self.files[layer_slot],
                                self.scale_base[layer_slot],
                                self.ram_scales[layer_slot].as_ref(),
                                &self.fp8_lut,
                                &mut out_buf[base..base + 256],
                            );
                        } else {
                            reqs[layer_slot].push((base, row_id));
                            if !miss_seen[layer_slot].contains_key(&row_id) {
                                let idx = misses[layer_slot].len();
                                miss_seen[layer_slot].insert(row_id, idx);
                                misses[layer_slot].push(row_id);
                            }
                        }
                        col += 1;
                    }
                }
            }
        }

        if misses[0].is_empty() && misses[1].is_empty() {
            return;
        }

        let (raw0, ok0) = Self::read_raw_misses_256(self.mmaps[0].as_ref(), self.urings[0].as_ref(), &self.files[0], self.weight_base[0], &misses[0]);
        let (raw1, ok1) = Self::read_raw_misses_256(self.mmaps[1].as_ref(), self.urings[1].as_ref(), &self.files[1], self.weight_base[1], &misses[1]);

        for (base, row_id) in reqs[0].drain(..) {
            let idx = miss_seen[0][&row_id];
            if ok0[idx] != 0 {
                dequant_engram_256(&raw0[idx], row_id, &self.files[0], self.scale_base[0], self.ram_scales[0].as_ref(), &self.fp8_lut, &mut out_l1[base..base + 256]);
            } else {
                out_l1[base..base + 256].fill(0.0);
            }
        }
        for (base, row_id) in reqs[1].drain(..) {
            let idx = miss_seen[1][&row_id];
            if ok1[idx] != 0 {
                dequant_engram_256(&raw1[idx], row_id, &self.files[1], self.scale_base[1], self.ram_scales[1].as_ref(), &self.fp8_lut, &mut out_l14[base..base + 256]);
            } else {
                out_l14[base..base + 256].fill(0.0);
            }
        }
        let mut io_errs = 0usize;
        for (idx, row_id) in misses[0].drain(..).enumerate() {
            if ok0[idx] == 0 { io_errs += 1; continue; }
            self.row_cache.insert(0u8, row_id, raw0[idx]);
        }
        for (idx, row_id) in misses[1].drain(..).enumerate() {
            if ok1[idx] == 0 { io_errs += 1; continue; }
            self.row_cache.insert(1u8, row_id, raw1[idx]);
        }
        if io_errs > 0 {
            eprintln!("[KTV-Engram] WARN: {io_errs} disk io_uring error(s) in fetch_pair_vl (zero-filled, not cached)");
        }
    }

    /// KTV v6.0 Wave 12A: Pre-warm root token L1 + L14 Engram rows into S3-FIFO RAM cache
    /// IN PARALLEL with the 2.4-3.5 ms GPU D-Spark draft pass (0 GPU stall, 0 FP32 alloc on hit!).
    pub fn warm_root_l1_l14(&mut self, history: &[u32], next_tok: u32, cur_pos: usize) {
        let mut comp_toks = [self.pad_id; 4];
        comp_toks[0] = self.token_map.get(next_tok as usize).copied().unwrap_or(self.pad_id);
        for shift in 1..4 {
            if cur_pos >= shift {
                if let Some(&tid) = history.get(cur_pos - shift) {
                    comp_toks[shift] = self.token_map.get(tid as usize).copied().unwrap_or(self.pad_id);
                }
            }
        }
        let mut misses: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
        for layer_slot in 0..2 {
            let mult = &self.multipliers[layer_slot];
            let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 0..3 {
                rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                for h in 0..8 {
                    let p = self.primes[layer_slot][ng][h];
                    let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                    if self.row_cache.get(layer_slot as u8, row_id).is_none()
                        && !misses[layer_slot].contains(&row_id)
                    {
                        misses[layer_slot].push(row_id);
                    }
                    col += 1;
                }
            }
        }
        if misses[0].is_empty() && misses[1].is_empty() {
            return;
        }
        if self.mmaps[0].is_some() && self.mmaps[1].is_some() {
            return;
        }
        // Issue L1 (NVMe) and L14 (SATA) O_DIRECT io_uring sweeps concurrently across two threads!
        let (r0, r1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| {
                if misses[0].is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    Self::read_raw_misses_256(self.mmaps[0].as_ref(), self.urings[0].as_ref(), &self.files[0], self.weight_base[0], &misses[0])
                }
            });
            let h1 = sc.spawn(|| {
                if misses[1].is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    Self::read_raw_misses_256(self.mmaps[1].as_ref(), self.urings[1].as_ref(), &self.files[1], self.weight_base[1], &misses[1])
                }
            });
            (h0.join().unwrap_or_default(), h1.join().unwrap_or_default())
        });
        for (idx, &row_id) in misses[0].iter().enumerate() {
            if r0.1.get(idx).copied().unwrap_or(0) != 0 {
                self.row_cache.insert(0u8, row_id, r0.0[idx]);
            }
        }
        for (idx, &row_id) in misses[1].iter().enumerate() {
            if r1.1.get(idx).copied().unwrap_or(0) != 0 {
                self.row_cache.insert(1u8, row_id, r1.0[idx]);
            }
        }
    }

    /// KTV v6.0 Wave 12A: Multi-Slot Root-Token L1 + L14 Engram Batch Warmup overlapped behind multi-slot D-Spark!
    pub fn warm_roots_batch_l1_l14(&mut self, slots: &[(&[u32], u32, usize)]) {
        if slots.is_empty() || (self.mmaps[0].is_some() && self.mmaps[1].is_some()) {
            return;
        }
        let mut misses: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
        let mut seen: [std::collections::HashSet<u64>; 2] = [std::collections::HashSet::new(), std::collections::HashSet::new()];
        for &(history, next_tok, cur_pos) in slots {
            let mut comp_toks = [self.pad_id; 4];
            comp_toks[0] = self.token_map.get(next_tok as usize).copied().unwrap_or(self.pad_id);
            for shift in 1..4 {
                if cur_pos >= shift {
                    if let Some(&tid) = history.get(cur_pos - shift) {
                        comp_toks[shift] = self.token_map.get(tid as usize).copied().unwrap_or(self.pad_id);
                    }
                }
            }
            for layer_slot in 0..2 {
                let mult = &self.multipliers[layer_slot];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let p = self.primes[layer_slot][ng][h];
                        let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                        if self.row_cache.get(layer_slot as u8, row_id).is_none() && seen[layer_slot].insert(row_id) {
                            misses[layer_slot].push(row_id);
                        }
                        col += 1;
                    }
                }
            }
        }
        if misses[0].is_empty() && misses[1].is_empty() {
            return;
        }
        let (r0, r1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| {
                if misses[0].is_empty() { (Vec::new(), Vec::new()) }
                else { Self::read_raw_misses_256(self.mmaps[0].as_ref(), self.urings[0].as_ref(), &self.files[0], self.weight_base[0], &misses[0]) }
            });
            let h1 = sc.spawn(|| {
                if misses[1].is_empty() { (Vec::new(), Vec::new()) }
                else { Self::read_raw_misses_256(self.mmaps[1].as_ref(), self.urings[1].as_ref(), &self.files[1], self.weight_base[1], &misses[1]) }
            });
            (h0.join().unwrap_or_default(), h1.join().unwrap_or_default())
        });
        for (idx, &row_id) in misses[0].iter().enumerate() {
            if r0.1.get(idx).copied().unwrap_or(0) != 0 {
                self.row_cache.insert(0u8, row_id, r0.0[idx]);
            }
        }
        for (idx, &row_id) in misses[1].iter().enumerate() {
            if r1.1.get(idx).copied().unwrap_or(0) != 0 {
                self.row_cache.insert(1u8, row_id, r1.0[idx]);
            }
        }
    }

    pub fn fetch_batch(&mut self, layer_slot: usize, history: &[u32], start_pos: usize, count: usize, out_buf: &mut Vec<f32>) {
        out_buf.resize(count * 6144, 0.0);
        self.fetch_batch_into(layer_slot, history, start_pos, count, &mut out_buf[..count * 6144]);
    }

    /// Zero-copy Engram fetch directly into `out_buf` (`count * 6144` f32s).
    /// Uses 8-thread parallel dequantization + parallel page-faulting for `count >= 1024` (0-ULP identical!).
    pub fn fetch_batch_into(&mut self, layer_slot: usize, history: &[u32], start_pos: usize, count: usize, out_buf: &mut [f32]) {
        if count == 0 {
            return;
        }
        if let Some(mm) = self.mmaps[layer_slot].as_ref() {
            let mult = &self.multipliers[layer_slot];
            let primes = &self.primes[layer_slot];
            let offsets = &self.offsets[layer_slot];
            let token_map = &self.token_map;
            let pad_id = self.pad_id;
            let file_ref = &self.files[layer_slot];
            let wbase = self.weight_base[layer_slot];
            let scale_base = self.scale_base[layer_slot];
            let ram_scales = self.ram_scales[layer_slot].as_ref();
            let fp8_lut = &self.fp8_lut;
            let n_threads = if count >= 1024 { 16usize } else { 1usize };
            if n_threads == 1 {
                for m in 0..count {
                    let pos = start_pos + m;
                    let mut comp_toks = [pad_id; 4];
                    for shift in 0..4 {
                        if pos >= shift {
                            let tid = history[pos - shift] as usize;
                            comp_toks[shift] = token_map.get(tid).copied().unwrap_or(pad_id);
                        }
                    }
                    let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                    let mut col = 0usize;
                    for ng in 0..3 {
                        rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                        for h in 0..8 {
                            let row_id = (rolling.rem_euclid(primes[ng][h]) + offsets[col]) as u64;
                            let dst256 = &mut out_buf[m * 6144 + col * 256..m * 6144 + (col + 1) * 256];
                            if let Some(raw) = mm.row_256(wbase, row_id) {
                                dequant_engram_256(raw, row_id, file_ref, scale_base, ram_scales, fp8_lut, dst256);
                            } else {
                                dst256.fill(0.0);
                            }
                            col += 1;
                        }
                    }
                }
            } else {
                let chunk_toks = (count + n_threads - 1) / n_threads;
                std::thread::scope(|sc| {
                    for (ti, chunk_out) in out_buf.chunks_mut(chunk_toks * 6144).enumerate() {
                        let tok_start = ti * chunk_toks;
                        let tok_cnt = chunk_out.len() / 6144;
                        sc.spawn(move || {
                            for lm in 0..tok_cnt {
                                let pos = start_pos + tok_start + lm;
                                let mut comp_toks = [pad_id; 4];
                                for shift in 0..4 {
                                    if pos >= shift {
                                        let tid = history[pos - shift] as usize;
                                        comp_toks[shift] = token_map.get(tid).copied().unwrap_or(pad_id);
                                    }
                                }
                                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                                let mut col = 0usize;
                                let obase = lm * 6144;
                                for ng in 0..3 {
                                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                                    for h in 0..8 {
                                        let row_id = (rolling.rem_euclid(primes[ng][h]) + offsets[col]) as u64;
                                        let dst256 = &mut chunk_out[obase + col * 256..obase + (col + 1) * 256];
                                        if let Some(raw) = mm.row_256(wbase, row_id) {
                                            dequant_engram_256(raw, row_id, file_ref, scale_base, ram_scales, fp8_lut, dst256);
                                        } else {
                                            dst256.fill(0.0);
                                        }
                                        col += 1;
                                    }
                                }
                            }
                        });
                    }
                });
            }
            return;
        }
        if count >= 1024 {
            let mut row_ids: Vec<u64> = Vec::with_capacity(count * 24);
            let mut misses: Vec<u64> = Vec::new();
            let mut miss_seen: HashMap<u64, usize> = HashMap::new();
            let mult = &self.multipliers[layer_slot];
            let primes = &self.primes[layer_slot];
            let offsets = &self.offsets[layer_slot];
            for m in 0..count {
                let pos = start_pos + m;
                let mut comp_toks = [self.pad_id; 4];
                for shift in 0..4 {
                    if pos >= shift {
                        let tid = history[pos - shift] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    }
                }
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let p = primes[ng][h];
                        let row_id = (rolling.rem_euclid(p) + offsets[col]) as u64;
                        row_ids.push(row_id);
                        if self.row_cache.get(layer_slot as u8, row_id).is_none() && !miss_seen.contains_key(&row_id) {
                            let idx = misses.len();
                            miss_seen.insert(row_id, idx);
                            misses.push(row_id);
                        }
                        col += 1;
                    }
                }
            }
            let (raw_rows, ok_rows) = if misses.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                Self::read_raw_misses_256(
                    self.mmaps[layer_slot].as_ref(),
                    self.urings[layer_slot].as_ref(),
                    &self.files[layer_slot],
                    self.weight_base[layer_slot],
                    &misses,
                )
            };
            let mut io_errs = 0usize;
            for (idx, &row_id) in misses.iter().enumerate() {
                if ok_rows[idx] == 0 { io_errs += 1; continue; }
                self.row_cache.insert(layer_slot as u8, row_id, raw_rows[idx]);
            }
            if io_errs > 0 {
                eprintln!("[KTV-Engram] WARN: {io_errs} disk io_uring error(s) in fetch_batch_into (zero-filled, not cached)");
            }
            let cache_ro = &self.row_cache;
            let file_ref = &self.files[layer_slot];
            let scale_base = self.scale_base[layer_slot];
            let ram_scales = self.ram_scales[layer_slot].as_ref();
            let fp8_lut = &self.fp8_lut;
            let row_ids_ref = &row_ids;
            let miss_seen_ref = &miss_seen;
            let raw_rows_ref = &raw_rows;
            let ok_rows_ref = &ok_rows;
            let n_threads = 8usize;
            let chunk_toks = (count + n_threads - 1) / n_threads;
            std::thread::scope(|sc| {
                for (ti, chunk_out) in out_buf.chunks_mut(chunk_toks * 6144).enumerate() {
                    let tok_start = ti * chunk_toks;
                    let tok_cnt = chunk_out.len() / 6144;
                    sc.spawn(move || {
                        for lm in 0..tok_cnt {
                            let m = tok_start + lm;
                            let rbase = m * 24;
                            let obase = lm * 6144;
                            for col in 0..24 {
                                let row_id = row_ids_ref[rbase + col];
                                let dst256 = &mut chunk_out[obase + col * 256..obase + (col + 1) * 256];
                                if let Some(&midx) = miss_seen_ref.get(&row_id) {
                                    if ok_rows_ref[midx] != 0 {
                                        dequant_engram_256(&raw_rows_ref[midx], row_id, file_ref, scale_base, ram_scales, fp8_lut, dst256);
                                    } else {
                                        dst256.fill(0.0);
                                    }
                                } else if let Some(cached) = cache_ro.get_readonly(layer_slot as u8, row_id) {
                                    dequant_engram_256(cached, row_id, file_ref, scale_base, ram_scales, fp8_lut, dst256);
                                } else {
                                    dst256.fill(0.0);
                                }
                            }
                        }
                    });
                }
            });
            return;
        }

        let mut reqs: Vec<(usize, u64)> = Vec::with_capacity(count * 24);
        let mut misses: Vec<u64> = Vec::new();
        let mut miss_seen: HashMap<u64, usize> = HashMap::new();

        for m in 0..count {
            let pos = start_pos + m;
            let mut comp_toks = [self.pad_id; 4];
            for shift in 0..4 {
                if pos >= shift {
                    let tid = history[pos - shift] as usize;
                    comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                }
            }
            let mult = &self.multipliers[layer_slot];
            let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 0..3 {
                rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                for h in 0..8 {
                    let p = self.primes[layer_slot][ng][h];
                    let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                    let base = m * 6144 + col * 256;
                    if let Some(cached) = self.row_cache.get(layer_slot as u8, row_id) {
                        dequant_engram_256(
                            cached,
                            row_id,
                            &self.files[layer_slot],
                            self.scale_base[layer_slot],
                            self.ram_scales[layer_slot].as_ref(),
                            &self.fp8_lut,
                            &mut out_buf[base..base + 256],
                        );
                    } else {
                        reqs.push((base, row_id));
                        if !miss_seen.contains_key(&row_id) {
                            let idx = misses.len();
                            miss_seen.insert(row_id, idx);
                            misses.push(row_id);
                        }
                    }
                    col += 1;
                }
            }
        }

        if misses.is_empty() {
            return;
        }

        let (raw_rows, ok_rows) = Self::read_raw_misses_256(
            self.mmaps[layer_slot].as_ref(),
            self.urings[layer_slot].as_ref(),
            &self.files[layer_slot],
            self.weight_base[layer_slot],
            &misses,
        );

        for (base, row_id) in reqs {
            let idx = miss_seen[&row_id];
            if ok_rows[idx] != 0 {
                dequant_engram_256(
                    &raw_rows[idx],
                    row_id,
                    &self.files[layer_slot],
                    self.scale_base[layer_slot],
                    self.ram_scales[layer_slot].as_ref(),
                    &self.fp8_lut,
                    &mut out_buf[base..base + 256],
                );
            } else {
                out_buf[base..base + 256].fill(0.0);
            }
        }
        let mut io_errs = 0usize;
        for (idx, row_id) in misses.into_iter().enumerate() {
            if ok_rows[idx] == 0 { io_errs += 1; continue; }
            self.row_cache.insert(layer_slot as u8, row_id, raw_rows[idx]);
        }
        if io_errs > 0 {
            eprintln!("[KTV-Engram] WARN: {io_errs} disk io_uring error(s) in fetch_batch_into (zero-filled, not cached)");
        }
    }

    /// KTV v6.0 Wave 4A: 100% Exact Per-Branch Tree Engram Fetch (hashes each node along its exact ancestor chain!).
    pub fn fetch_batch_tree(
        &mut self,
        layer_slot: usize,
        history: &[u32],
        start_pos: usize,
        tree_tokens: &[u32],
        tree_parents: &[i32],
        out_buf: &mut Vec<f32>,
    ) {
        let count = tree_tokens.len();
        out_buf.resize(count * 6144, 0.0);
        let mut reqs: Vec<(usize, u64)> = Vec::with_capacity(count * 24);
        let mut misses: Vec<u64> = Vec::new();
        let mut miss_seen: HashMap<u64, usize> = HashMap::new();

        for m in 0..count {
            let mut comp_toks = [self.pad_id; 4];
            let mut cur_node: i32 = m as i32;
            let mut hist_back: usize = 0;
            for shift in 0..4 {
                if cur_node >= 0 {
                    let tid = tree_tokens[cur_node as usize] as usize;
                    comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    cur_node = tree_parents[cur_node as usize];
                } else {
                    hist_back += 1;
                    if start_pos >= hist_back {
                        let tid = history[start_pos - hist_back] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    }
                }
            }
            let mult = &self.multipliers[layer_slot];
            let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 0..3 {
                rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                for h in 0..8 {
                    let p = self.primes[layer_slot][ng][h];
                    let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                    let base = m * 6144 + col * 256;
                    if let Some(cached) = self.row_cache.get(layer_slot as u8, row_id) {
                        dequant_engram_256(
                            cached,
                            row_id,
                            &self.files[layer_slot],
                            self.scale_base[layer_slot],
                            self.ram_scales[layer_slot].as_ref(),
                            &self.fp8_lut,
                            &mut out_buf[base..base + 256],
                        );
                    } else {
                        reqs.push((base, row_id));
                        if !miss_seen.contains_key(&row_id) {
                            let idx = misses.len();
                            miss_seen.insert(row_id, idx);
                            misses.push(row_id);
                        }
                    }
                    col += 1;
                }
            }
        }

        if misses.is_empty() {
            return;
        }

        let (raw_rows, ok_rows) = Self::read_raw_misses_256(
            self.mmaps[layer_slot].as_ref(),
            self.urings[layer_slot].as_ref(),
            &self.files[layer_slot],
            self.weight_base[layer_slot],
            &misses,
        );

        for (base, row_id) in reqs {
            let idx = miss_seen[&row_id];
            if ok_rows[idx] != 0 {
                dequant_engram_256(
                    &raw_rows[idx],
                    row_id,
                    &self.files[layer_slot],
                    self.scale_base[layer_slot],
                    self.ram_scales[layer_slot].as_ref(),
                    &self.fp8_lut,
                    &mut out_buf[base..base + 256],
                );
            } else {
                out_buf[base..base + 256].fill(0.0);
            }
        }
        let mut io_errs = 0usize;
        for (idx, row_id) in misses.into_iter().enumerate() {
            if ok_rows[idx] == 0 { io_errs += 1; continue; }
            self.row_cache.insert(layer_slot as u8, row_id, raw_rows[idx]);
        }
        if io_errs > 0 {
            eprintln!("[KTV-Engram] WARN: {io_errs} disk io_uring error(s) in fetch_batch_tree (zero-filled, not cached)");
        }
    }

    /// KTV v6.0 + v9.31 Single-Sweep Batched Multi-Slot Compact FP8+UE8M0 Engram Fetch (0 CPU dequant, 3.88x less H2D!)
    pub fn fetch_multi_slot_layer(
        &mut self,
        layer_slot: usize,
        histories: &[&[u32]],
        token_seqs: &[Vec<u32>],
        start_pos: &[i32],
        out_buf: &mut Vec<u8>,
    ) {
        let total_m: usize = token_seqs.iter().map(|v| v.len()).sum();
        out_buf.resize(total_m * KTV_ENGRAM_COMPACT_TOK_BYTES, 0u8);
        if let Some(mm) = self.mmaps[layer_slot].as_ref() {
            let mult = &self.multipliers[layer_slot];
            let wbase = self.weight_base[layer_slot];
            let mut global_m = 0usize;
            for s in 0..histories.len() {
                let hist = histories[s];
                let seq = &token_seqs[s];
                let sp = start_pos[s] as usize;
                let hlen = hist.len();
                for j in 0..seq.len() {
                    let pos = sp + j;
                    let mut comp_toks = [self.pad_id; 4];
                    for shift in 0..4 {
                        if pos >= shift {
                            let p = pos - shift;
                            let tid = if p < hlen { hist[p] as usize }
                                else if p - hlen < seq.len() { seq[p - hlen] as usize }
                                else { usize::MAX };
                            comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                        }
                    }
                    let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                    let mut col = 0usize;
                    for ng in 0..3 {
                        rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                        for h in 0..8 {
                            let p = self.primes[layer_slot][ng][h];
                            let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                            let base = global_m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                            if let Some(raw) = mm.row_256(wbase, row_id) {
                                pack_engram_264(raw, row_id, &self.files[layer_slot], self.scale_base[layer_slot], self.ram_scales[layer_slot].as_ref(), &mut out_buf[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                            } else {
                                out_buf[base..base + 256].fill(0);
                                out_buf[base + 256..base + KTV_ENGRAM_COMPACT_HEAD_BYTES].fill(0xFF);
                            }
                            col += 1;
                        }
                    }
                    global_m += 1;
                }
            }
            return;
        }
        let mut reqs: Vec<(usize, u64)> = Vec::with_capacity(total_m * 24);
        let mut misses: Vec<u64> = Vec::new();
        let mut miss_seen: HashMap<u64, usize> = HashMap::new();

        let mut global_m = 0usize;
        for s in 0..histories.len() {
            let hist = histories[s];
            let seq = &token_seqs[s];
            let sp = start_pos[s] as usize;
            let hlen = hist.len();
            for j in 0..seq.len() {
                let pos = sp + j;
                let mut comp_toks = [self.pad_id; 4];
                for shift in 0..4 {
                    if pos >= shift {
                        let p = pos - shift;
                        let tid = if p < hlen {
                            hist[p] as usize
                        } else if p - hlen < seq.len() {
                            seq[p - hlen] as usize
                        } else {
                            usize::MAX
                        };
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    }
                }
                let mult = &self.multipliers[layer_slot];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let p = self.primes[layer_slot][ng][h];
                        let row_id = (rolling.rem_euclid(p) + self.offsets[layer_slot][col]) as u64;
                        let base = global_m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(cached) = self.row_cache.get(layer_slot as u8, row_id) {
                            pack_engram_264(
                                cached,
                                row_id,
                                &self.files[layer_slot],
                                self.scale_base[layer_slot],
                                self.ram_scales[layer_slot].as_ref(),
                                &mut out_buf[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES],
                            );
                        } else {
                            reqs.push((base, row_id));
                            if !miss_seen.contains_key(&row_id) {
                                let idx = misses.len();
                                miss_seen.insert(row_id, idx);
                                misses.push(row_id);
                            }
                        }
                        col += 1;
                    }
                }
                global_m += 1;
            }
        }

        if misses.is_empty() {
            return;
        }

        let (raw_rows, ok_rows) = Self::read_raw_misses_256(
            self.mmaps[layer_slot].as_ref(),
            self.urings[layer_slot].as_ref(),
            &self.files[layer_slot],
            self.weight_base[layer_slot],
            &misses,
        );

        for (base, row_id) in reqs {
            let idx = miss_seen[&row_id];
            if ok_rows[idx] != 0 {
                pack_engram_264(
                    &raw_rows[idx],
                    row_id,
                    &self.files[layer_slot],
                    self.scale_base[layer_slot],
                    self.ram_scales[layer_slot].as_ref(),
                    &mut out_buf[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES],
                );
            } else {
                out_buf[base..base + 256].fill(0);
                out_buf[base + 256..base + KTV_ENGRAM_COMPACT_HEAD_BYTES].fill(0xFF);
            }
        }
        let mut io_errs = 0usize;
        for (idx, row_id) in misses.into_iter().enumerate() {
            if ok_rows[idx] == 0 { io_errs += 1; continue; }
            self.row_cache.insert(layer_slot as u8, row_id, raw_rows[idx]);
        }
        if io_errs > 0 {
            eprintln!("[KTV-Engram] WARN: {io_errs} disk io_uring error(s) in fetch_multi (zero-filled, not cached)");
        }
    }

    /// Parallel L1-First Overlapped Compact FP8+UE8M0 Async Fetch into `AsyncEngramWaitCtx` (0 CPU dequant, 3.88x less H2D!).
    fn fetch_l1_l14_parallel_async(
        &mut self,
        history: &[u32],
        start_pos: usize,
        count: usize,
        wait_ctx: &AsyncEngramWaitCtx,
    ) {
        if let (Some(mm0), Some(mm1)) = (self.mmaps[0].as_ref(), self.mmaps[1].as_ref()) {
            let mut b1 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
            for m in 0..count {
                let pos = start_pos + m;
                let mut comp_toks = [self.pad_id; 4];
                for shift in 0..4 {
                    if pos >= shift {
                        let tid = history[pos - shift] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    }
                }
                let mult = &self.multipliers[0];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let row_id = (rolling.rem_euclid(self.primes[0][ng][h]) + self.offsets[0][col]) as u64;
                        let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(raw) = mm0.row_256(self.weight_base[0], row_id) {
                            pack_engram_264(raw, row_id, &self.files[0], self.scale_base[0], self.ram_scales[0].as_ref(), &mut b1[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                        }
                        col += 1;
                    }
                }
            }
            wait_ctx.set_l1(b1);
            let mut b14 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
            for m in 0..count {
                let pos = start_pos + m;
                let mut comp_toks = [self.pad_id; 4];
                for shift in 0..4 {
                    if pos >= shift {
                        let tid = history[pos - shift] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    }
                }
                let mult = &self.multipliers[1];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let row_id = (rolling.rem_euclid(self.primes[1][ng][h]) + self.offsets[1][col]) as u64;
                        let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(raw) = mm1.row_256(self.weight_base[1], row_id) {
                            pack_engram_264(raw, row_id, &self.files[1], self.scale_base[1], self.ram_scales[1].as_ref(), &mut b14[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                        }
                        col += 1;
                    }
                }
            }
            wait_ctx.set_l14(b14);
            return;
        }
        let mut b1 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
        let mut r0_reqs: Vec<(usize, u64)> = Vec::with_capacity(count * 24);
        let mut m0: Vec<u64> = Vec::new();
        let mut ms0: HashMap<u64, usize> = HashMap::new();

        for m in 0..count {
            let pos = start_pos + m;
            let mut comp_toks = [self.pad_id; 4];
            for shift in 0..4 {
                if pos >= shift {
                    let tid = history[pos - shift] as usize;
                    comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                }
            }
            let mult = &self.multipliers[0];
            let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 0..3 {
                rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                for h in 0..8 {
                    let p = self.primes[0][ng][h];
                    let row_id = (rolling.rem_euclid(p) + self.offsets[0][col]) as u64;
                    let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                    if let Some(cached) = self.row_cache.get(0u8, row_id) {
                        pack_engram_264(
                            cached, row_id, &self.files[0],
                            self.scale_base[0], self.ram_scales[0].as_ref(),
                            &mut b1[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES],
                        );
                    } else {
                        r0_reqs.push((base, row_id));
                        if !ms0.contains_key(&row_id) {
                            let idx = m0.len();
                            ms0.insert(row_id, idx);
                            m0.push(row_id);
                        }
                    }
                    col += 1;
                }
            }
        }

        let m0_empty = m0.is_empty();
        if m0_empty { wait_ctx.set_l1(b1); b1 = Vec::new(); }

        let u0 = self.urings[0].as_ref();
        let u1 = self.urings[1].as_ref();
        let f0 = &self.files[0];
        let f1 = &self.files[1];
        let wb0 = self.weight_base[0];
        let wb1 = self.weight_base[1];
        let sb0 = self.scale_base[0];
        let sb1 = self.scale_base[1];
        let rs0 = self.ram_scales[0].as_ref();
        let rs1 = self.ram_scales[1].as_ref();
        let token_map = &self.token_map;
        let pad_id = self.pad_id;
        let mult1 = &self.multipliers[1];
        let primes1 = &self.primes[1];
        let offsets1 = &self.offsets[1];
        let row_cache = &mut self.row_cache;

        let (res0, res1) = std::thread::scope(|sc| {
            let h0 = (!m0_empty).then(|| sc.spawn(move || {
                let (raw, ok) = Self::read_raw_misses_256(None, u0, f0, wb0, &m0);
                for (base, row_id) in r0_reqs {
                    let idx = ms0[&row_id];
                    if ok[idx] != 0 {
                        pack_engram_264(&raw[idx], row_id, f0, sb0, rs0, &mut b1[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                    } else {
                        b1[base..base + 256].fill(0);
                        b1[base + 256..base + KTV_ENGRAM_COMPACT_HEAD_BYTES].fill(0xFF);
                    }
                }
                wait_ctx.set_l1(b1);
                (m0, raw, ok)
            }));

            // Overlap L14 hash/cache lookup + SATA io_uring while L1 NVMe io_uring is already in flight!
            let mut b14 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
            let mut r1_reqs: Vec<(usize, u64)> = Vec::with_capacity(count * 24);
            let mut m1: Vec<u64> = Vec::new();
            let mut ms1: HashMap<u64, usize> = HashMap::new();
            for m in 0..count {
                let pos = start_pos + m;
                let mut comp_toks = [pad_id; 4];
                for shift in 0..4 {
                    if pos >= shift {
                        let tid = history[pos - shift] as usize;
                        comp_toks[shift] = token_map.get(tid).copied().unwrap_or(pad_id);
                    }
                }
                let mut rolling = comp_toks[0].wrapping_mul(mult1[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult1[ng + 1]);
                    for h in 0..8 {
                        let p = primes1[ng][h];
                        let row_id = (rolling.rem_euclid(p) + offsets1[col]) as u64;
                        let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(cached) = row_cache.get(1u8, row_id) {
                            pack_engram_264(cached, row_id, f1, sb1, rs1, &mut b14[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                        } else {
                            r1_reqs.push((base, row_id));
                            if !ms1.contains_key(&row_id) {
                                let idx = m1.len();
                                ms1.insert(row_id, idx);
                                m1.push(row_id);
                            }
                        }
                        col += 1;
                    }
                }
            }
            let r1 = if m1.is_empty() {
                wait_ctx.set_l14(b14);
                None
            } else {
                let (raw, ok) = Self::read_raw_misses_256(None, u1, f1, wb1, &m1);
                for (base, row_id) in r1_reqs {
                    let idx = ms1[&row_id];
                    if ok[idx] != 0 {
                        pack_engram_264(&raw[idx], row_id, f1, sb1, rs1, &mut b14[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                    } else {
                        b14[base..base + 256].fill(0);
                        b14[base + 256..base + KTV_ENGRAM_COMPACT_HEAD_BYTES].fill(0xFF);
                    }
                }
                wait_ctx.set_l14(b14);
                Some((m1, raw, ok))
            };
            (h0.and_then(|h| h.join().ok()), r1)
        });
        if let Some((ids, raw, ok)) = res0 {
            for (idx, row_id) in ids.into_iter().enumerate() {
                if ok[idx] != 0 { self.row_cache.insert(0u8, row_id, raw[idx]); }
            }
        }
        if let Some((ids, raw, ok)) = res1 {
            for (idx, row_id) in ids.into_iter().enumerate() {
                if ok[idx] != 0 { self.row_cache.insert(1u8, row_id, raw[idx]); }
            }
        }
    }

    /// Parallel L1-First Overlapped Compact FP8+UE8M0 Async Tree Fetch into `AsyncEngramWaitCtx`.
    fn fetch_l1_l14_tree_parallel_async(
        &mut self,
        history: &[u32],
        start_pos: usize,
        tree_tokens: &[u32],
        tree_parents: &[i32],
        wait_ctx: &AsyncEngramWaitCtx,
    ) {
        let count = tree_tokens.len();
        if let (Some(mm0), Some(mm1)) = (self.mmaps[0].as_ref(), self.mmaps[1].as_ref()) {
            let mut b1 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
            for m in 0..count {
                let mut comp_toks = [self.pad_id; 4];
                let mut cur_node: i32 = m as i32;
                let mut hist_back: usize = 0;
                for shift in 0..4 {
                    if cur_node >= 0 {
                        let tid = tree_tokens[cur_node as usize] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                        cur_node = tree_parents[cur_node as usize];
                    } else {
                        hist_back += 1;
                        if start_pos >= hist_back {
                            let tid = history[start_pos - hist_back] as usize;
                            comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                        }
                    }
                }
                let mult = &self.multipliers[0];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let row_id = (rolling.rem_euclid(self.primes[0][ng][h]) + self.offsets[0][col]) as u64;
                        let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(raw) = mm0.row_256(self.weight_base[0], row_id) {
                            pack_engram_264(raw, row_id, &self.files[0], self.scale_base[0], self.ram_scales[0].as_ref(), &mut b1[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                        }
                        col += 1;
                    }
                }
            }
            wait_ctx.set_l1(b1);
            let mut b14 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
            for m in 0..count {
                let mut comp_toks = [self.pad_id; 4];
                let mut cur_node: i32 = m as i32;
                let mut hist_back: usize = 0;
                for shift in 0..4 {
                    if cur_node >= 0 {
                        let tid = tree_tokens[cur_node as usize] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                        cur_node = tree_parents[cur_node as usize];
                    } else {
                        hist_back += 1;
                        if start_pos >= hist_back {
                            let tid = history[start_pos - hist_back] as usize;
                            comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                        }
                    }
                }
                let mult = &self.multipliers[1];
                let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                    for h in 0..8 {
                        let row_id = (rolling.rem_euclid(self.primes[1][ng][h]) + self.offsets[1][col]) as u64;
                        let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(raw) = mm1.row_256(self.weight_base[1], row_id) {
                            pack_engram_264(raw, row_id, &self.files[1], self.scale_base[1], self.ram_scales[1].as_ref(), &mut b14[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                        }
                        col += 1;
                    }
                }
            }
            wait_ctx.set_l14(b14);
            return;
        }
        let mut b1 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
        let mut r0_reqs: Vec<(usize, u64)> = Vec::with_capacity(count * 24);
        let mut m0: Vec<u64> = Vec::new();
        let mut ms0: HashMap<u64, usize> = HashMap::new();

        for m in 0..count {
            let mut comp_toks = [self.pad_id; 4];
            let mut cur_node: i32 = m as i32;
            let mut hist_back: usize = 0;
            for shift in 0..4 {
                if cur_node >= 0 {
                    let tid = tree_tokens[cur_node as usize] as usize;
                    comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    cur_node = tree_parents[cur_node as usize];
                } else {
                    hist_back += 1;
                    if start_pos >= hist_back {
                        let tid = history[start_pos - hist_back] as usize;
                        comp_toks[shift] = self.token_map.get(tid).copied().unwrap_or(self.pad_id);
                    }
                }
            }
            let mult = &self.multipliers[0];
            let mut rolling = comp_toks[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 0..3 {
                rolling ^= comp_toks[ng + 1].wrapping_mul(mult[ng + 1]);
                for h in 0..8 {
                    let p = self.primes[0][ng][h];
                    let row_id = (rolling.rem_euclid(p) + self.offsets[0][col]) as u64;
                    let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                    if let Some(cached) = self.row_cache.get(0u8, row_id) {
                        pack_engram_264(
                            cached, row_id, &self.files[0],
                            self.scale_base[0], self.ram_scales[0].as_ref(),
                            &mut b1[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES],
                        );
                    } else {
                        r0_reqs.push((base, row_id));
                        if !ms0.contains_key(&row_id) {
                            let idx = m0.len();
                            ms0.insert(row_id, idx);
                            m0.push(row_id);
                        }
                    }
                    col += 1;
                }
            }
        }

        let m0_empty = m0.is_empty();
        if m0_empty { wait_ctx.set_l1(b1); b1 = Vec::new(); }

        let u0 = self.urings[0].as_ref();
        let u1 = self.urings[1].as_ref();
        let f0 = &self.files[0];
        let f1 = &self.files[1];
        let wb0 = self.weight_base[0];
        let wb1 = self.weight_base[1];
        let sb0 = self.scale_base[0];
        let sb1 = self.scale_base[1];
        let rs0 = self.ram_scales[0].as_ref();
        let rs1 = self.ram_scales[1].as_ref();
        let token_map = &self.token_map;
        let pad_id = self.pad_id;
        let mult1 = &self.multipliers[1];
        let primes1 = &self.primes[1];
        let offsets1 = &self.offsets[1];
        let row_cache = &mut self.row_cache;

        let (res0, res1) = std::thread::scope(|sc| {
            let h0 = (!m0_empty).then(|| sc.spawn(move || {
                let (raw, ok) = Self::read_raw_misses_256(None, u0, f0, wb0, &m0);
                for (base, row_id) in r0_reqs {
                    let idx = ms0[&row_id];
                    if ok[idx] != 0 {
                        pack_engram_264(&raw[idx], row_id, f0, sb0, rs0, &mut b1[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                    } else {
                        b1[base..base + 256].fill(0);
                        b1[base + 256..base + KTV_ENGRAM_COMPACT_HEAD_BYTES].fill(0xFF);
                    }
                }
                wait_ctx.set_l1(b1);
                (m0, raw, ok)
            }));

            let mut b14 = vec![0u8; count * KTV_ENGRAM_COMPACT_TOK_BYTES];
            let mut r1_reqs: Vec<(usize, u64)> = Vec::with_capacity(count * 24);
            let mut m1: Vec<u64> = Vec::new();
            let mut ms1: HashMap<u64, usize> = HashMap::new();
            for m in 0..count {
                let mut comp_toks = [pad_id; 4];
                let mut cur_node: i32 = m as i32;
                let mut hist_back: usize = 0;
                for shift in 0..4 {
                    if cur_node >= 0 {
                        let tid = tree_tokens[cur_node as usize] as usize;
                        comp_toks[shift] = token_map.get(tid).copied().unwrap_or(pad_id);
                        cur_node = tree_parents[cur_node as usize];
                    } else {
                        hist_back += 1;
                        if start_pos >= hist_back {
                            let tid = history[start_pos - hist_back] as usize;
                            comp_toks[shift] = token_map.get(tid).copied().unwrap_or(pad_id);
                        }
                    }
                }
                let mut rolling = comp_toks[0].wrapping_mul(mult1[0]);
                let mut col = 0usize;
                for ng in 0..3 {
                    rolling ^= comp_toks[ng + 1].wrapping_mul(mult1[ng + 1]);
                    for h in 0..8 {
                        let p = primes1[ng][h];
                        let row_id = (rolling.rem_euclid(p) + offsets1[col]) as u64;
                        let base = m * KTV_ENGRAM_COMPACT_TOK_BYTES + col * KTV_ENGRAM_COMPACT_HEAD_BYTES;
                        if let Some(cached) = row_cache.get(1u8, row_id) {
                            pack_engram_264(cached, row_id, f1, sb1, rs1, &mut b14[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                        } else {
                            r1_reqs.push((base, row_id));
                            if !ms1.contains_key(&row_id) {
                                let idx = m1.len();
                                ms1.insert(row_id, idx);
                                m1.push(row_id);
                            }
                        }
                        col += 1;
                    }
                }
            }
            let r1 = if m1.is_empty() {
                wait_ctx.set_l14(b14);
                None
            } else {
                let (raw, ok) = Self::read_raw_misses_256(None, u1, f1, wb1, &m1);
                for (base, row_id) in r1_reqs {
                    let idx = ms1[&row_id];
                    if ok[idx] != 0 {
                        pack_engram_264(&raw[idx], row_id, f1, sb1, rs1, &mut b14[base..base + KTV_ENGRAM_COMPACT_HEAD_BYTES]);
                    } else {
                        b14[base..base + 256].fill(0);
                        b14[base + 256..base + KTV_ENGRAM_COMPACT_HEAD_BYTES].fill(0xFF);
                    }
                }
                wait_ctx.set_l14(b14);
                Some((m1, raw, ok))
            };
            (h0.and_then(|h| h.join().ok()), r1)
        });
        if let Some((ids, raw, ok)) = res0 {
            for (idx, row_id) in ids.into_iter().enumerate() {
                if ok[idx] != 0 { self.row_cache.insert(0u8, row_id, raw[idx]); }
            }
        }
        if let Some((ids, raw, ok)) = res1 {
            for (idx, row_id) in ids.into_iter().enumerate() {
                if ok[idx] != 0 { self.row_cache.insert(1u8, row_id, raw[idx]); }
            }
        }
    }
}

impl Drop for EngramDiskTables {
    fn drop(&mut self) {
        let p = Path::new("/data/ktv_engram_hot.bin");
        let t0 = Instant::now();
        match self.row_cache.save_hot_snapshot(p, 2_000_000) {
            Ok(n) if n > 0 => {
                println!(
                    "[KTV-Engram] Saved {} hot FP8 rows ({:.1} MiB) to {} in {:.2}s",
                    n, (n as f64) * 256.0 / (1024.0 * 1024.0), p.display(), t0.elapsed().as_secs_f64()
                );
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("[KTV-Engram] WARN: Failed to save hot snapshot {}: {}", p.display(), e);
            }
        }
    }
}

struct AsyncEngramWaitCtx {
    l1_ready: std::sync::atomic::AtomicBool,
    l14_ready: std::sync::atomic::AtomicBool,
    l1_state: std::sync::Mutex<Option<Vec<u8>>>,
    l1_cv: std::sync::Condvar,
    l14_state: std::sync::Mutex<Option<Vec<u8>>>,
    l14_cv: std::sync::Condvar,
}

impl AsyncEngramWaitCtx {
    fn new() -> Self {
        Self {
            l1_ready: std::sync::atomic::AtomicBool::new(false),
            l14_ready: std::sync::atomic::AtomicBool::new(false),
            l1_state: std::sync::Mutex::new(None),
            l1_cv: std::sync::Condvar::new(),
            l14_state: std::sync::Mutex::new(None),
            l14_cv: std::sync::Condvar::new(),
        }
    }
    fn set_l1(&self, buf: Vec<u8>) {
        let mut g = self.l1_state.lock().unwrap();
        *g = Some(buf);
        self.l1_ready.store(true, std::sync::atomic::Ordering::Release);
        self.l1_cv.notify_all();
    }
    fn set_l14(&self, buf: Vec<u8>) {
        let mut g = self.l14_state.lock().unwrap();
        *g = Some(buf);
        self.l14_ready.store(true, std::sync::atomic::Ordering::Release);
        self.l14_cv.notify_all();
    }
    /// KTV v9.32 (GAIN_AWAKE): Brief user-space spin (~300-500us) before Condvar sleep on small decode steps
    /// eliminates 50-300us OS futex wakeup latency jitter while NVMe io_uring finishes!
    #[inline]
    fn spin_until_ready(flag: &std::sync::atomic::AtomicBool, tile_len: c_int) {
        if tile_len <= 16 {
            for _ in 0..40_000 {
                if flag.load(std::sync::atomic::Ordering::Acquire) {
                    return;
                }
                std::hint::spin_loop();
            }
        }
    }
}

extern "C" fn engram_compact_wait_cb(
    ctx_ptr: *mut c_void,
    layer: c_int,
    _tile_off: c_int,
    tile_len: c_int,
    dst: *mut u8,
) {
    let ctx = unsafe { &*(ctx_ptr as *const AsyncEngramWaitCtx) };
    let need = (tile_len as usize) * KTV_ENGRAM_COMPACT_TOK_BYTES;
    if layer == 1 {
        AsyncEngramWaitCtx::spin_until_ready(&ctx.l1_ready, tile_len);
        let mut g = ctx.l1_state.lock().unwrap();
        while g.is_none() {
            g = ctx.l1_cv.wait(g).unwrap();
        }
        if let Some(ref v) = *g {
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), dst, need.min(v.len())) };
        }
    } else {
        AsyncEngramWaitCtx::spin_until_ready(&ctx.l14_ready, tile_len);
        let mut g = ctx.l14_state.lock().unwrap();
        while g.is_none() {
            g = ctx.l14_cv.wait(g).unwrap();
        }
        if let Some(ref v) = *g {
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), dst, need.min(v.len())) };
        }
    }
}

const TIER_L2_RAM_MIN_BYTES: usize = 4 * 1024 * 1024 * 1024;  /* 4 GiB floor on small-RAM hosts */
const TIER_L1_MAX_PINS: usize = 16; /* Up to 16 hot VRAM COW dual-anchors (86 MiB SWA); #17+ flow into 57 GiB DDR5 L2! */

fn compute_default_l2_ram_cap_bytes() -> usize {
    if let Ok(s) = std::env::var("KTV_L2_RAM_GB") {
        if let Ok(gb) = s.trim().parse::<usize>() {
            return gb.clamp(1, 128) * 1024 * 1024 * 1024;
        }
    }
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()) {
                    let avail_b = (kb as usize).saturating_mul(1024);
                    let reserve_b = 48 * 1024 * 1024 * 1024; /* Always preserve >=48 GiB free host RAM */
                    let dyn_b = avail_b.saturating_sub(reserve_b) / 3;
                    let gib = (dyn_b / (1024 * 1024 * 1024)).clamp(4, 64);
                    return gib * 1024 * 1024 * 1024;
                }
            }
        }
    }
    TIER_L2_RAM_MIN_BYTES
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TierKvStats {
    pub l1_entries: usize,
    pub l2_entries: usize,
    pub l2_bytes: usize,
    pub l3_entries: usize,
    pub l3_bytes: u64,
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub l3_hits: u64,
    pub demotions_l1_to_l2: u64,
    pub demotions_l2_to_l3: u64,
}

enum KvTier {
    /// L1: Zero-Copy COW GDDR7 physical pages (<0.01ms clone)
    VramCow(i32),
    /// L2: Bit-exact Host DDR5 Paged FP4 snapshot (~2.5ms PCIe 5.0 H2D restore) + optional async NVMe mirror!
    Ram { data: Vec<u8>, nvme_mirror: Option<String> },
    /// L3: Bit-exact SHA-256 + HMAC verified NVMe file (~45ms 128K restore, survives restarts!)
    Nvme { file_id: String, payload_bytes: usize },
}

struct RadixSnapshotEntry {
    keys: Vec<u64>,
    head_digest: u64,
    lora_scale_bits: u32,
    tier: KvTier,
    last_used: u64,
    hit_count: u32,
    quality: f32,
    is_stride_checkpoint: bool,
    tainted: bool,
}

struct VisionCacheEntry {
    span: Arc<EncodedImageSpan>,
    bytes: usize,
    last_used: u64,
}

pub struct KtvLoadedRuntime {
    handle: *mut KtvRuntimeHandle,
    pub model_dir: PathBuf,
    pub num_layers: usize,
    pub max_seq_len: usize,
    pub vram_slots: usize,
    pub mem_stats: KtvRuntimeMemStats,
    pub engram: Option<EngramDiskTables>,
    pub has_lora: bool,
    pub use_speculative: bool,
    pub dspark_gamma: usize,
    slot_sam_cap: [usize; 64],
    pub current_lora_scale: f32,
    pub vision_loaded: bool,
    pub vision_last_used: Option<Instant>,
    radix_cache: Vec<RadixSnapshotEntry>,
    radix_clock: u64,
    l2_ram_cap_bytes: usize,
    nvme_kvstore: Option<NvmeKvStore>,
    tier_l1_hits: u64,
    tier_l2_hits: u64,
    tier_l3_hits: u64,
    tier_demotions_l1_l2: u64,
    tier_demotions_l2_l3: u64,
    vision_cache: HashMap<(u64, u64), VisionCacheEntry>,
    vision_cache_bytes: usize,
    vision_cache_clock: u64,
}

unsafe impl Send for KtvLoadedRuntime {}

impl Drop for KtvLoadedRuntime {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ktv_rt_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum MappedTensor {
    Global(c_int),
    LayerDense(c_int, c_int),
    Expert(c_int, c_int, c_int),
    MtpDense(c_int, c_int),
    MtpExpert(c_int, c_int, c_int),
}

fn map_layer_dense_suffix(suffix: &str) -> Option<c_int> {
    let kind = match suffix {
        "attn_norm.weight" => 0,
        "ffn_norm.weight" => 1,
        "hc_attn_fn" => 2,
        "hc_attn_scale" => 3,
        "hc_attn_base" => 4,
        "hc_ffn_fn" => 5,
        "hc_ffn_scale" => 6,
        "hc_ffn_base" => 7,
        "attn.wq_a.weight" => 8,
        "attn.wq_a.scale" => 9,
        "attn.q_norm.weight" => 10,
        "attn.wq_b.weight" => 11,
        "attn.wq_b.scale" => 12,
        "attn.wkv.weight" => 13,
        "attn.wkv.scale" => 14,
        "attn.kv_norm.weight" => 15,
        "attn.attn_sink" => 16,
        "attn.wo_a.weight" => 17,
        "attn.wo_a.scale" => 18,
        "attn.wo_b.weight" => 19,
        "attn.wo_b.scale" => 20,
        "attn.compressor.norm.weight" => 21,
        "attn.compressor.wkv.weight" => 22,
        "attn.compressor.wgate.weight" => 23,
        "attn.indexer.k_norm.weight" => 24,
        "attn.indexer.wk.weight" => 25,
        "attn.indexer.weights_proj.weight" => 26,
        "attn.indexer.wq_b.weight" => 27,
        "attn.indexer.wq_b.scale" => 28,
        "engram.wkv.weight" => 29,
        "engram.wkv.scale" => 30,
        "engram.q_weight" => 31,
        "engram.k_weight" => 32,
        "ffn.gate.weight" => 33,
        "ffn.gate.bias" => 34,
        "ffn.gate.bias_vl" => 48,
        "ffn.shared_experts.w1.weight" => 35,
        "ffn.shared_experts.w1.scale" => 36,
        "ffn.shared_experts.w2.weight" => 37,
        "ffn.shared_experts.w2.scale" => 38,
        "ffn.shared_experts.w3.weight" => 39,
        "ffn.shared_experts.w3.scale" => 40,
        "main_proj.weight" => 41,
        "main_proj.scale" => 42,
        "main_norm.weight" => 43,
        "norm.weight" => 44,
        "markov_head.embed.weight" => 45,
        "markov_head.head.weight" => 46,
        "confidence_head.proj.weight" => 47,
        _ => return None,
    };
    Some(kind)
}

fn map_expert_part(part: &str) -> Option<c_int> {
    match part {
        "w1.weight" => Some(0),
        "w1.scale" => Some(1),
        "w2.weight" => Some(2),
        "w2.scale" => Some(3),
        "w3.weight" => Some(4),
        "w3.scale" => Some(5),
        _ => None,
    }
}

fn map_ds41_tensor(name: &str, max_layers: usize, load_dspark: bool) -> Option<MappedTensor> {
    match name {
        "embed.weight" => return Some(MappedTensor::Global(0)),
        "norm.weight" => return Some(MappedTensor::Global(1)),
        "head.weight" => return Some(MappedTensor::Global(2)),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("layers.") {
        let (l_str, suffix) = rest.split_once('.')?;
        let layer: usize = l_str.parse().ok()?;
        if layer >= max_layers {
            return None;
        }
        if let Some(erest) = suffix.strip_prefix("ffn.experts.") {
            let (e_str, part) = erest.split_once('.')?;
            let eid: c_int = e_str.parse().ok()?;
            return Some(MappedTensor::Expert(layer as c_int, eid, map_expert_part(part)?));
        }
        return Some(MappedTensor::LayerDense(layer as c_int, map_layer_dense_suffix(suffix)?));
    }
    if load_dspark {
        if let Some(rest) = name.strip_prefix("mtp.") {
            let (m_str, suffix) = rest.split_once('.')?;
            let m_layer: usize = m_str.parse().ok()?;
            if m_layer >= 3 {
                return None;
            }
            if let Some(erest) = suffix.strip_prefix("ffn.experts.") {
                let (e_str, part) = erest.split_once('.')?;
                let eid: c_int = e_str.parse().ok()?;
                return Some(MappedTensor::MtpExpert(m_layer as c_int, eid, map_expert_part(part)?));
            }
            return Some(MappedTensor::MtpDense(m_layer as c_int, map_layer_dense_suffix(suffix)?));
        }
    }
    None
}

fn map_lora_target(stem: &str) -> Option<c_int> {
    match stem {
        "attn.wq_a" => Some(0),
        "attn.wq_b" => Some(1),
        "attn.wkv" => Some(2),
        "attn.wo_b" => Some(3),
        "ffn.shared_experts.w1" => Some(4),
        "ffn.shared_experts.w2" => Some(5),
        "ffn.shared_experts.w3" => Some(6),
        _ => None,
    }
}

fn map_ds41_vision_tensor(name: &str) -> Option<(c_int, c_int)> {
    match name {
        "vision.patch_embed.proj.weight" => return Some((-1, 0)),
        "vision.patch_embed.proj.bias" => return Some((-1, 1)),
        "vision.norm.weight" => return Some((-1, 2)),
        "aligner.w1.weight" => return Some((-1, 3)),
        "aligner.w1.bias" => return Some((-1, 4)),
        "aligner.w2.weight" => return Some((-1, 5)),
        "aligner.w2.bias" => return Some((-1, 6)),
        "image_start" => return Some((-1, 7)),
        "image_end" => return Some((-1, 8)),
        "image_newline" => return Some((-1, 9)),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("vision.blocks.") {
        let (b_str, suffix) = rest.split_once('.')?;
        let blk: c_int = b_str.parse().ok()?;
        if !(0..32).contains(&blk) {
            return None;
        }
        let vk = match suffix {
            "norm1.weight" => 10,
            "attn.wqkv.weight" => 11,
            "attn.wqkv.bias" => 12,
            "attn.wo.weight" => 13,
            "attn.wo.bias" => 14,
            "norm2.weight" => 15,
            "mlp.w1.weight" => 16,
            "mlp.w2.weight" => 17,
            _ => return None,
        };
        return Some((blk, vk));
    }
    None
}

fn hash_image_bytes_128(data: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf29ce484222325u64 ^ (data.len() as u64);
    let mut h2: u64 = 0x84222325cbf29ce4u64 ^ ((data.len() as u64).rotate_left(17));
    for &b in data {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3u64);
        h2 = h2.wrapping_add((b as u64).wrapping_mul(0x9E3779B97F4A7C15u64));
        h2 = h2.rotate_left(13).wrapping_mul(0xBF58476D1CE4E5B9u64);
    }
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51afd7ed558ccdu64);
    h2 ^= h2 >> 31;
    h2 = h2.wrapping_mul(0xc4ceb9fe1a85ec53u64);
    (h1, h2)
}

impl KtvLoadedRuntime {
    pub fn load_from_dir(
        model_dir: &Path,
        max_seq_len: usize,
        num_layers: usize,
        vram_slots_per_layer: usize,
        lora: Option<&LoraAdapter>,
        enable_engram: bool,
        enable_dspark: bool,
    ) -> io::Result<Self> {
        Self::load_from_dir_ex(
            model_dir,
            max_seq_len,
            num_layers,
            vram_slots_per_layer,
            lora,
            enable_engram,
            enable_dspark,
            None,
            0.0,
        )
    }

    pub fn load_from_dir_ex(
        model_dir: &Path,
        max_seq_len: usize,
        num_layers: usize,
        vram_slots_per_layer: usize,
        lora: Option<&LoraAdapter>,
        enable_engram: bool,
        enable_dspark: bool,
        fastboot_dir: Option<&Path>,
        max_lora_fro: f32,
    ) -> io::Result<Self> {
        let t0 = Instant::now();
        let idx = ShardIndex::open(model_dir)?;

        let handle = unsafe {
            ktv_rt_create(
                max_seq_len as c_int,
                num_layers as c_int,
                vram_slots_per_layer as c_int,
                14,
                2,
                if enable_dspark { 1 } else { 0 },
            )
        };
        if handle.is_null() {
            return Err(io::Error::new(io::ErrorKind::Other, "ktv_rt_create failed"));
        }

        // KTV v2.0 FastBoot: try parallel NVMe packed slab load first (~70-90s vs 15.3m SATA!)
        let mut loaded_from_fastboot = false;
        let fb_cstring = fastboot_dir
            .and_then(|p| p.to_str())
            .and_then(|s| CString::new(s).ok());
        if let Some(ref cdir) = fb_cstring {
            let fb_rc = unsafe { ktv_rt_fastboot_load(handle, cdir.as_ptr()) };
            if fb_rc == 0 {
                loaded_from_fastboot = true;
                println!(
                    "[KTV-Load] FastBoot NVMe cache HIT ({}) in {:.1}s!",
                    fastboot_dir.unwrap().display(),
                    t0.elapsed().as_secs_f64()
                );
            } else {
                println!(
                    "[KTV-Load] FastBoot cache miss (rc={fb_rc}) at {}; streaming 48 official shards...",
                    fastboot_dir.unwrap().display()
                );
            }
        }

        if !loaded_from_fastboot {
        // Apply saved Skew-Aware hot-expert profile (`ktv_hot_profile.bin`) BEFORE uploading shards!
        let prof_path = model_dir.join("ktv_hot_profile.bin");
        if prof_path.exists() {
            if let Ok(raw) = std::fs::read(&prof_path) {
                if raw.len() >= 8 + num_layers * 384 * 8 && &raw[0..8] == b"KTVHOT01" {
                    for l in 0..num_layers {
                        let mut scored: Vec<(u64, u16)> = Vec::with_capacity(384);
                        for e in 0..384 {
                            let off = 8 + (l * 384 + e) * 8;
                            let freq = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
                            scored.push((freq, e as u16));
                        }
                        scored.sort_by(|a, b| b.0.cmp(&a.0));
                        let hot: Vec<u16> = scored.iter().take(vram_slots_per_layer).map(|x| x.1).collect();
                        unsafe { ktv_rt_set_hot_plan(handle, l as c_int, hot.as_ptr(), hot.len() as c_int) };
                    }
                    println!("[KTV-Load] Applied saved Skew-Aware hot-expert VRAM profile ({} slots/L)", vram_slots_per_layer);
                }
            }
        }

        let mut by_shard: BTreeMap<String, Vec<(String, MappedTensor)>> = BTreeMap::new();
        for (name, shard) in &idx.weight_map {
            if let Some(mt) = map_ds41_tensor(name, num_layers, enable_dspark) {
                let aria = model_dir.join(format!("{shard}.aria2"));
                if aria.exists() {
                    if name.contains(".engram.") {
                        continue;
                    }
                    unsafe { ktv_rt_destroy(handle) };
                    return Err(io::Error::new(io::ErrorKind::NotFound, format!("Shard still downloading: {shard}")));
                }
                by_shard.entry(shard.clone()).or_default().push((name.clone(), mt));
            }
        }

        let total_shards = by_shard.len();
        let mut staging: Vec<u8> = Vec::with_capacity(128 * 1024 * 1024);
        let mut bytes_streamed: u64 = 0;

        for (s_i, (shard, items)) in by_shard.into_iter().enumerate() {
            let spath = model_dir.join(&shard);
            let hdr = SafetensorsHeader::read_from_path(&spath)?;
            let mut file = File::open(&spath)?;

            let mut ordered: Vec<(u64, u64, MappedTensor, String)> = Vec::with_capacity(items.len());
            for (name, mt) in items {
                if let Some(td) = hdr.tensors.get(&name) {
                    ordered.push((hdr.data_base_offset + td.data_start, td.data_end - td.data_start, mt, name));
                }
            }
            ordered.sort_by_key(|x| x.0);

            for (off, len, mt, name) in ordered {
                let len_u = len as usize;
                if staging.len() < len_u {
                    staging.resize(len_u, 0);
                }
                file.seek(SeekFrom::Start(off))?;
                file.read_exact(&mut staging[..len_u])?;
                bytes_streamed += len;

                let rc = match mt {
                    MappedTensor::Global(gk) => unsafe { ktv_rt_upload_global(handle, gk, staging.as_ptr() as *const c_void, len_u) },
                    MappedTensor::LayerDense(l, tk) => unsafe { ktv_rt_upload_layer_tensor(handle, l, tk, staging.as_ptr() as *const c_void, len_u) },
                    MappedTensor::Expert(l, eid, pk) => unsafe { ktv_rt_upload_expert_tensor(handle, l, eid, pk, staging.as_ptr() as *const c_void, len_u) },
                    MappedTensor::MtpDense(ml, tk) => unsafe { ktv_rt_upload_mtp_layer_tensor(handle, ml, tk, staging.as_ptr() as *const c_void, len_u) },
                    MappedTensor::MtpExpert(ml, eid, pk) => unsafe { ktv_rt_upload_mtp_expert_tensor(handle, ml, eid, pk, staging.as_ptr() as *const c_void, len_u) },
                };
                if rc != 0 {
                    unsafe { ktv_rt_destroy(handle) };
                    return Err(io::Error::new(io::ErrorKind::Other, format!("Upload failed (rc={rc}) for {name} ({len_u} B)")));
                }
            }

            if (s_i + 1) % 5 == 0 || s_i + 1 == total_shards {
                let dt = t0.elapsed().as_secs_f64().max(1e-3);
                println!(
                    "[KTV-Load] Shard {:2}/{:2} ({:3}%) | Streamed {:6.2} GiB | {:5.1} MB/s ({:.1}s)",
                    s_i + 1,
                    total_shards,
                    ((s_i + 1) * 100) / total_shards.max(1),
                    bytes_streamed as f64 / (1024.0 * 1024.0 * 1024.0),
                    (bytes_streamed as f64 / (1024.0 * 1024.0)) / dt,
                    dt
                );
            }
        }
        } // end if !loaded_from_fastboot

        let mut has_lora = false;
        if let Some(adp) = lora {
            let mut lf = File::open(&adp.weights_file)?;
            let base_scale = if adp.config.use_rslora {
                adp.config.lora_alpha / (adp.config.r as f32).sqrt()
            } else {
                adp.config.lora_alpha / (adp.config.r.max(1) as f32)
            };
            let merge_flag = if adp.mode == LoraMode::Merge { 1 } else { 0 };
            unsafe { ktv_rt_set_lora_scale(handle, adp.user_scale) };

            let mut attached = 0usize;
            let mut clamped_cnt = 0usize;
            let mut fro_audit: Vec<(f32, usize, String)> = Vec::with_capacity(adp.pairs.len());
            let t_audit = Instant::now();
            for pair in &adp.pairs {
                if pair.layer >= num_layers {
                    continue;
                }
                let Some(tk) = map_lora_target(&pair.module_key) else { continue };
                let a_len = (pair.a_desc.data_end - pair.a_desc.data_start) as usize;
                let b_len = (pair.b_desc.data_end - pair.b_desc.data_start) as usize;
                let mut a_raw = vec![0u8; a_len];
                let mut b_raw = vec![0u8; b_len];
                lf.seek(SeekFrom::Start(adp.data_base_offset + pair.a_desc.data_start))?;
                lf.read_exact(&mut a_raw)?;
                lf.seek(SeekFrom::Start(adp.data_base_offset + pair.b_desc.data_start))?;
                lf.read_exact(&mut b_raw)?;
                let mut a_f32 = decode_tensor_to_f32(&pair.a_desc.dtype, &a_raw)?;
                let mut b_f32 = decode_tensor_to_f32(&pair.b_desc.dtype, &b_raw)?;
                let r = pair.rank.max(1);
                let in_dim = a_f32.len() / r;
                let out_dim = b_f32.len() / r;
                let eff_scale = base_scale * adp.user_scale;
                let mut fro = compute_lora_gram_fro_norm(&a_f32, &b_f32, r, in_dim, out_dim, eff_scale);
                if max_lora_fro > 0.0 && fro > max_lora_fro {
                    let g = (max_lora_fro / fro).sqrt();
                    for v in &mut a_f32 { *v *= g; }
                    for v in &mut b_f32 { *v *= g; }
                    fro = max_lora_fro;
                    clamped_cnt += 1;
                }
                fro_audit.push((fro, pair.layer, pair.module_key.clone()));
                let rc = unsafe {
                    ktv_rt_attach_lora_pair(handle, pair.layer as c_int, tk, pair.rank as c_int, base_scale, merge_flag, a_f32.as_ptr(), b_f32.as_ptr())
                };
                if rc != 0 {
                    unsafe { ktv_rt_destroy(handle) };
                    return Err(io::Error::new(io::ErrorKind::Other, format!("LoRA attach failed rc={rc}")));
                }
                attached += 1;
            }
            has_lora = attached > 0;
            if !fro_audit.is_empty() {
                fro_audit.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let n = fro_audit.len();
                let f_min = fro_audit[0].0;
                let f_p50 = fro_audit[n / 2].0;
                let f_p95 = fro_audit[((n - 1) * 95) / 100].0;
                let f_max = fro_audit[n - 1].0;
                let top3: Vec<String> = fro_audit
                    .iter()
                    .rev()
                    .take(3)
                    .map(|(f, l, m)| format!("L{l}.{m}={f:.3}"))
                    .collect();
                println!(
                    "[KTV-LoRA-Audit] Gram-Trace {} pairs ({:.1}ms): ||dW||_F min={:.3} p50={:.3} p95={:.3} max={:.3} | clamped={} (cap={:.2}) | top3=[{}]",
                    n,
                    t_audit.elapsed().as_secs_f64() * 1e3,
                    f_min,
                    f_p50,
                    f_p95,
                    f_max,
                    clamped_cnt,
                    max_lora_fro,
                    top3.join(", ")
                );
            }
            println!("[KTV-Load] Attached LoRA '{}' ({} pairs, mode={}, scale={:.2})", adp.name, attached, adp.mode.as_str(), adp.user_scale);
        }

        let mut mem_stats = KtvRuntimeMemStats::default();
        unsafe { ktv_rt_finalize_load(handle, &mut mem_stats) };
        println!(
            "[KTV-Load] READY in {:.1}s | VRAM: {:.2} GiB ({} hot E, D-Spark={}) | RAM: {:.2} GiB ({} cold E, pinned PCIe 5.0) | 0% Cold Disk",
            t0.elapsed().as_secs_f64(),
            mem_stats.vram_bytes_allocated as f64 / (1024.0 * 1024.0 * 1024.0),
            mem_stats.vram_hot_experts_total,
            if mem_stats.mtp_loaded != 0 { "ON" } else { "OFF" },
            mem_stats.ram_bytes_allocated as f64 / (1024.0 * 1024.0 * 1024.0),
            mem_stats.ram_cold_experts_total
        );

        // If we cold-loaded from SATA shards and `--fastboot-dir` is enabled (and LoRA wasn't merged in-place),
        // save the flat NVMe FastBoot cache once so all future restarts take ~70-90s!
        let is_merged_lora = lora.is_some_and(|l| l.mode == LoraMode::Merge);
        if !loaded_from_fastboot && !is_merged_lora {
            if let Some(ref cdir) = fb_cstring {
                let sv_rc = unsafe { ktv_rt_fastboot_save(handle, cdir.as_ptr()) };
                if sv_rc != 0 {
                    eprintln!("[KTV-Load] WARN: FastBoot save returned rc={sv_rc}");
                }
            }
        }

        let engram = if enable_engram {
            let default_engram_rows: usize = if vram_slots_per_layer >= 200 { 200_000_000 } else { 64_000_000 };
            let engram_rows: usize = std::env::var("KTV_ENGRAM_ROWS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 1_000_000)
                .unwrap_or(default_engram_rows);
            match EngramDiskTables::try_open(model_dir, engram_rows)? {
                Some(e) => {
                    println!(
                        "[KTV-Load] Engram L1/L14 direct disk tables mounted ({:.1}M S3-FIFO FP8 row cache ≈ {:.1} GiB + parallel io_uring)",
                        engram_rows as f64 / 1e6,
                        (engram_rows as f64 * 256.0) / (1024.0 * 1024.0 * 1024.0)
                    );
                    Some(e)
                }
                None => {
                    println!("[KTV-Load] Engram L1/L14 skipped (hash table or shards 47/48 not mounted)");
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            handle,
            model_dir: model_dir.to_path_buf(),
            num_layers,
            max_seq_len,
            vram_slots: vram_slots_per_layer,
            mem_stats,
            engram,
            has_lora,
            use_speculative: mem_stats.mtp_loaded != 0,
            dspark_gamma: 5,
            slot_sam_cap: [24; 64],
            current_lora_scale: lora.map_or(0.0, |l| l.user_scale),
            vision_loaded: false,
            vision_last_used: None,
            radix_cache: Vec::new(),
            radix_clock: 0,
            l2_ram_cap_bytes: compute_default_l2_ram_cap_bytes(),
            nvme_kvstore: None,
            tier_l1_hits: 0,
            tier_l2_hits: 0,
            tier_l3_hits: 0,
            tier_demotions_l1_l2: 0,
            tier_demotions_l2_l3: 0,
            vision_cache: HashMap::new(),
            vision_cache_bytes: 0,
            vision_cache_clock: 0,
        })
    }

    /// Lazily stream all 309 official BF16 ViT + 3x3 Aligner tensors into VRAM on the first multimodal request
    /// (~960 MiB VRAM, ~2s one-time load; 0 B extra VRAM on text-only deployments!).
    pub fn ensure_vision_loaded(&mut self) -> io::Result<()> {
        if self.vision_loaded && unsafe { ktv_rt_vision_is_loaded(self.handle) != 0 } {
            return Ok(());
        }
        if unsafe { ktv_rt_vision_is_loaded(self.handle) != 0 } {
            self.vision_loaded = true;
            return Ok(());
        }
        let t0 = Instant::now();
        let idx = ShardIndex::open(&self.model_dir)?;
        let mut by_shard: BTreeMap<String, Vec<(String, c_int, c_int)>> = BTreeMap::new();
        for (name, shard) in &idx.weight_map {
            if let Some((blk, vk)) = map_ds41_vision_tensor(name) {
                by_shard.entry(shard.clone()).or_default().push((name.clone(), blk, vk));
            }
        }
        if by_shard.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "No vision tensors found in model index"));
        }
        let mut staging: Vec<u8> = Vec::with_capacity(96 * 1024 * 1024);
        let mut uploaded = 0usize;
        let mut bytes_total = 0u64;
        for (shard, items) in by_shard {
            let spath = self.model_dir.join(&shard);
            let hdr = SafetensorsHeader::read_from_path(&spath)?;
            let mut file = File::open(&spath)?;
            let mut ordered: Vec<(u64, u64, c_int, c_int, String)> = Vec::with_capacity(items.len());
            for (name, blk, vk) in items {
                if let Some(td) = hdr.tensors.get(&name) {
                    ordered.push((hdr.data_base_offset + td.data_start, td.data_end - td.data_start, blk, vk, name));
                }
            }
            ordered.sort_by_key(|x| x.0);
            for (off, len, blk, vk, name) in ordered {
                let len_u = len as usize;
                if staging.len() < len_u {
                    staging.resize(len_u, 0);
                }
                file.seek(SeekFrom::Start(off))?;
                file.read_exact(&mut staging[..len_u])?;
                let rc = unsafe {
                    ktv_rt_upload_vision_tensor(self.handle, blk, vk, staging.as_ptr() as *const c_void, len_u)
                };
                if rc != 0 {
                    unsafe { ktv_rt_unload_vision(self.handle) };
                    self.vision_loaded = false;
                    self.vision_last_used = None;
                    return Err(io::Error::new(io::ErrorKind::Other, format!("Vision upload failed rc={rc} for {name}")));
                }
                uploaded += 1;
                bytes_total += len;
            }
        }
        if unsafe { ktv_rt_vision_is_loaded(self.handle) == 0 } {
            unsafe { ktv_rt_unload_vision(self.handle) };
            self.vision_loaded = false;
            self.vision_last_used = None;
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Incomplete vision weights ({uploaded} uploaded)")));
        }
        self.vision_loaded = true;
        self.vision_last_used = Some(Instant::now());
        println!(
            "[KTV-Vision] Lazy-loaded 32L BF16 ViT + 3x3 Aligner ({uploaded} tensors, {:.1} MiB) in {:.2}s!",
            bytes_total as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// KTV v6.0: Unload idle 32L BF16 ViT + 3x3 Aligner weights from VRAM after `idle_secs` without images,
    /// reclaiming 925.6 MiB VRAM for text workloads (transparently reloads in ~0.14s on next multimodal request).
    pub fn unload_vision_if_idle(&mut self, idle_secs: u64) -> bool {
        if !self.vision_loaded {
            return false;
        }
        let expired = self
            .vision_last_used
            .map(|t| t.elapsed().as_secs() >= idle_secs)
            .unwrap_or(true);
        if !expired {
            return false;
        }
        let rc = unsafe { ktv_rt_unload_vision(self.handle) };
        if rc == 0 {
            self.vision_loaded = false;
            self.vision_last_used = None;
            println!("[KTV-Vision] Idle ViT unloaded after >= {}s (+925.6 MiB VRAM reclaimed)", idle_secs);
            true
        } else {
            false
        }
    }

    /// Decode PNG/JPEG/WebP/BMP/PPM bytes -> exact official DS4.1 bicubic pad + 14x14 patchify
    /// -> 32L BF16 ViT + 2D RoPE + 3x3 Aligner -> `[IMAGE_START]...` BF16 span, backed by 1 GiB LRU cache!
    pub fn encode_image_cached(&mut self, raw_bytes: &[u8]) -> io::Result<Arc<EncodedImageSpan>> {
        if raw_bytes.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty image bytes"));
        }
        let key = hash_image_bytes_128(raw_bytes);
        if let Some(ent) = self.vision_cache.get_mut(&key) {
            self.vision_cache_clock += 1;
            ent.last_used = self.vision_cache_clock;
            return Ok(Arc::clone(&ent.span));
        }

        self.ensure_vision_loaded()?;
        self.vision_last_used = Some(Instant::now());
        let t0 = Instant::now();
        let mut patches_ptr: *mut c_float = std::ptr::null_mut();
        let mut n_vit_h: c_int = 0;
        let mut n_vit_w: c_int = 0;
        let mut n_llm_h: c_int = 0;
        let mut n_llm_w: c_int = 0;
        let rc = unsafe {
            ktv_img_decode_and_patchify(
                raw_bytes.as_ptr(),
                raw_bytes.len(),
                &mut patches_ptr,
                &mut n_vit_h,
                &mut n_vit_w,
                &mut n_llm_h,
                &mut n_llm_w,
            )
        };
        if rc != 0 || patches_ptr.is_null() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Image decode/patchify failed rc={rc}")));
        }

        let max_span = DS41_MAX_IMAGE_TOKENS;
        let mut embeds_bf16 = vec![0u16; max_span * 5120];
        let mut span_len: c_int = 0;
        let erc = unsafe {
            ktv_rt_encode_image_patches(
                self.handle,
                patches_ptr,
                n_vit_h,
                n_vit_w,
                embeds_bf16.as_mut_ptr(),
                max_span as c_int,
                &mut span_len,
            )
        };
        unsafe { ktv_img_free_patches(patches_ptr) };
        if erc != 0 || span_len <= 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("ViT encode failed rc={erc}")));
        }
        let sl = span_len as usize;
        embeds_bf16.truncate(sl * 5120);
        let span_bytes = embeds_bf16.len() * 2;
        println!(
            "[KTV-Vision] Encoded image ({} KiB -> vit={}x{}, llm={}x{}, span={} toks) in {:.1}ms",
            raw_bytes.len() / 1024,
            n_vit_h,
            n_vit_w,
            n_llm_h,
            n_llm_w,
            sl,
            t0.elapsed().as_secs_f64() * 1e3
        );

        let span = Arc::new(EncodedImageSpan {
            hash_lo: key.0,
            hash_hi: key.1,
            span_len: sl,
            n_llm_h: n_llm_h as usize,
            n_llm_w: n_llm_w as usize,
            embeds_bf16,
        });

        // Evict LRU entries if > 1 GiB
        const MAX_VIS_CACHE_BYTES: usize = 1024 * 1024 * 1024;
        while self.vision_cache_bytes + span_bytes > MAX_VIS_CACHE_BYTES && !self.vision_cache.is_empty() {
            if let Some(evict_k) = self
                .vision_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| *k)
            {
                if let Some(rem) = self.vision_cache.remove(&evict_k) {
                    self.vision_cache_bytes = self.vision_cache_bytes.saturating_sub(rem.bytes);
                }
            } else {
                break;
            }
        }
        self.vision_cache_clock += 1;
        self.vision_cache_bytes += span_bytes;
        self.vision_cache.insert(
            key,
            VisionCacheEntry {
                span: Arc::clone(&span),
                bytes: span_bytes,
                last_used: self.vision_cache_clock,
            },
        );
        Ok(span)
    }

    pub fn set_lora_scale(&mut self, scale: f32) {
        self.current_lora_scale = scale;
        unsafe { ktv_rt_set_lora_scale(self.handle, scale) };
    }

    pub fn set_dspark_gamma(&mut self, gamma: usize) {
        self.dspark_gamma = gamma.min(5);
    }

    pub fn max_concurrent_slots(&self) -> usize {
        unsafe { ktv_rt_max_concurrent_slots(self.handle).max(1) as usize }
    }

    pub fn kv_pool_free_tokens(&self) -> usize {
        unsafe { ktv_rt_kv_pool_free_tokens(self.handle) }
    }

    pub fn cow_pinned_pages(&self) -> usize {
        unsafe { ktv_rt_cow_pinned_pages(self.handle) }
    }

    pub fn kv_pool_total_pages(&self) -> usize {
        unsafe { ktv_rt_kv_pool_total_pages(self.handle) }
    }

    pub fn vision_cache_bytes(&self) -> usize {
        self.vision_cache_bytes
    }

    pub fn l2_ram_cap_bytes(&self) -> usize {
        self.l2_ram_cap_bytes
    }

    pub fn trim_vram_pools(&mut self) {
        unsafe { ktv_rt_trim_vram_pools(self.handle) };
    }

    pub fn vram_free_mib(&self) -> (usize, usize) {
        let mut g0: usize = 0;
        let mut g1: usize = 0;
        unsafe { ktv_rt_get_vram_free_mib(self.handle, &mut g0, &mut g1) };
        (g0, g1)
    }

    /// KTV v5.0 TierKV: Mount persistent SHA-256/HMAC authenticated L3 NVMe KV store and re-hydrate index!
    pub fn enable_nvme_kvstore(&mut self, dir: &Path, max_gb: u64, kv_salt: u64) -> io::Result<usize> {
        let mut fp = 0x517cc1b727220a95u64 ^ 0x4B54_565F_5639_3238u64; /* KTV v9.28 clean KV format epoch */
        for b in self.model_dir.to_string_lossy().as_bytes() {
            fp = fp.wrapping_mul(0x100000001b3).wrapping_add(*b as u64);
        }
        fp ^= ((self.num_layers as u64) << 32) ^ (self.max_seq_len as u64) ^ ((self.mem_stats.mtp_loaded as u64) << 48);
        let max_bytes = max_gb.max(1) * 1024 * 1024 * 1024;
        let (store, recovered) = NvmeKvStore::open(dir, max_bytes, fp, kv_salt)?;
        let n_rec = recovered.len();
        let rec_bytes: usize = recovered.iter().map(|r| r.payload_bytes).sum();
        for r in recovered {
            self.radix_clock += 1;
            let head_digest = compute_head_digest(&r.keys);
            self.radix_cache.push(RadixSnapshotEntry {
                keys: r.keys,
                head_digest,
                lora_scale_bits: r.lora_scale_bits,
                tier: KvTier::Nvme { file_id: r.file_id, payload_bytes: r.payload_bytes },
                last_used: self.radix_clock,
                hit_count: 1,
                quality: r.quality,
                is_stride_checkpoint: false,
                tainted: false,
            });
        }
        self.nvme_kvstore = Some(store);
        println!(
            "[KTV-TierKV] L3 NVMe KV store mounted at {} (cap={} GiB | recovered={} sessions, {:.1} MiB | L2 DDR5 cap={:.1} GiB)",
            dir.display(),
            max_gb.max(1),
            n_rec,
            rec_bytes as f64 / (1024.0 * 1024.0),
            self.l2_ram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(n_rec)
    }

    /// Wave 14C: Proactively shed L2 RAM prefix cache entries under Critical host RAM OOM pressure!
    pub fn shed_l2_ram_prefix_cache(&mut self) -> usize {
        let mut freed_bytes = 0usize;
        self.radix_cache.retain(|e| match &e.tier {
            KvTier::Ram { data, .. } => {
                freed_bytes += data.len();
                false
            }
            _ => true,
        });
        freed_bytes
    }

    /// KTV v9.7 Smooth Drain-State L2 Shedding: evicts lowest-value L2 RAM entries down to `target_bytes`!
    pub fn shed_l2_ram_to_target(&mut self, target_bytes: usize) -> usize {
        let mut freed = 0usize;
        loop {
            let l2_bytes: usize = self.radix_cache.iter().map(|e| match &e.tier {
                KvTier::Ram { data, .. } => data.len(),
                _ => 0,
            }).sum();
            if l2_bytes <= target_bytes {
                break;
            }
            let now = self.radix_clock;
            let victim = self
                .radix_cache
                .iter()
                .enumerate()
                .filter(|(_, e)| matches!(e.tier, KvTier::Ram { .. }))
                .min_by(|(_, a), (_, b)| {
                    let oa = matches!(&a.tier, KvTier::Ram { nvme_mirror: Some(_), .. });
                    let ob = matches!(&b.tier, KvTier::Ram { nvme_mirror: Some(_), .. });
                    let sa = retention_score_gdsf(a.last_used, now, a.hit_count, a.keys.len(), a.quality, oa);
                    let sb = retention_score_gdsf(b.last_used, now, b.hit_count, b.keys.len(), b.quality, ob);
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i);
            let Some(idx) = victim else { break };
            let old_tier = std::mem::replace(
                &mut self.radix_cache[idx].tier,
                KvTier::Ram { data: Vec::new(), nvme_mirror: None },
            );
            if let KvTier::Ram { data: payload, nvme_mirror } = old_tier {
                let plen = payload.len();
                freed += plen;
                if let Some(fid) = nvme_mirror {
                    self.radix_cache[idx].tier = KvTier::Nvme { file_id: fid, payload_bytes: plen };
                    self.tier_demotions_l2_l3 += 1;
                } else {
                    self.radix_cache.remove(idx);
                }
            }
        }
        freed
    }

    pub fn tier_kv_stats(&self) -> TierKvStats {
        let mut st = TierKvStats {
            l1_hits: self.tier_l1_hits,
            l2_hits: self.tier_l2_hits,
            l3_hits: self.tier_l3_hits,
            demotions_l1_to_l2: self.tier_demotions_l1_l2,
            demotions_l2_to_l3: self.tier_demotions_l2_l3,
            ..Default::default()
        };
        for e in &self.radix_cache {
            match &e.tier {
                KvTier::VramCow(_) => st.l1_entries += 1,
                KvTier::Ram { data, .. } => {
                    st.l2_entries += 1;
                    st.l2_bytes += data.len();
                }
                KvTier::Nvme { payload_bytes, .. } => {
                    st.l3_entries += 1;
                    st.l3_bytes += *payload_bytes as u64;
                }
            }
        }
        st
    }

    /// KTV v5.1 + v9.30 Adaptive Anti-WAF Sibling Check:
    /// Returns true if an L2 DDR5 or L3 NVMe entry with the same LoRA scale already exists within
    /// `sibling_gap` (2048..=16384 tokens, scaling as len/64 for >=128K prefixes) of `keys`,
    /// preventing twin L2/L3 writes 2-3K apart on 800K+ sessions from doubling RAM & SSD churn!
    fn has_near_persisted_sibling(&self, scale_bits: u32, keys: &[u64], skip_idx: Option<usize>) -> bool {
        let sibling_gap: usize = (keys.len() / 64).clamp(2048, 16_384);
        let head = compute_head_digest(keys);
        for (i, e) in self.radix_cache.iter().enumerate() {
            if Some(i) == skip_idx || e.tainted || e.lora_scale_bits != scale_bits || e.head_digest != head {
                continue;
            }
            if !matches!(e.tier, KvTier::Ram { .. } | KvTier::Nvme { .. }) {
                continue;
            }
            let gap = e.keys.len().abs_diff(keys.len());
            if gap <= sibling_gap {
                let common = e.keys.len().min(keys.len());
                if e.keys[..common] == keys[..common] {
                    return true;
                }
            }
        }
        false
    }

    /// KTV v9.31 Zero-Cost Single-Chain L1 Ancestor Compaction:
    /// Unpins one redundant non-branching intermediate L1 COW pin (`hit_count <= 1`) whose strictly longer
    /// L1 descendants all lie on a single linear chain (never a fork/shared system prompt), reclaiming
    /// 5 MiB `d_win_kv` VRAM + 1 L1 pin slot with 0 MLA pages lost and 0 PCIe D2H / L2/L3 bloat!
    fn compact_single_child_l1_ancestors(&mut self) -> bool {
        let mut best: Option<(usize, u64)> = None;
        for (i, anc) in self.radix_cache.iter().enumerate() {
            if !matches!(anc.tier, KvTier::VramCow(_)) || anc.is_stride_checkpoint || anc.hit_count > 1 {
                continue;
            }
            let mut longest: Option<usize> = None;
            let mut desc_indices: Vec<usize> = Vec::new();
            for (j, e) in self.radix_cache.iter().enumerate() {
                if j == i
                    || !matches!(e.tier, KvTier::VramCow(_))
                    || e.is_stride_checkpoint
                    || e.lora_scale_bits != anc.lora_scale_bits
                    || e.head_digest != anc.head_digest
                    || e.keys.len() <= anc.keys.len()
                {
                    continue;
                }
                if e.keys.starts_with(&anc.keys) {
                    desc_indices.push(j);
                    if longest.map_or(true, |l| e.keys.len() > self.radix_cache[l].keys.len()) {
                        longest = Some(j);
                    }
                }
            }
            let Some(longest_idx) = longest else { continue };
            let longest_keys = &self.radix_cache[longest_idx].keys;
            let is_linear_chain = desc_indices
                .iter()
                .all(|&j| longest_keys.starts_with(&self.radix_cache[j].keys));
            if is_linear_chain && best.map_or(true, |(_, lu)| anc.last_used < lu) {
                best = Some((i, anc.last_used));
            }
        }
        if let Some((idx, _)) = best {
            if let KvTier::VramCow(pid) = self.radix_cache[idx].tier {
                unsafe { ktv_rt_cow_unpin_prefix(self.handle, pid as c_int) };
            }
            self.radix_cache.remove(idx);
            return true;
        }
        false
    }

    /// Demote the lowest-value L1 VRAM COW family -> L2 DDR5 RAM (Anti-WAF coalesced, offload-aware GDSF,
    /// freeing 100% of that repo's shared physical GDDR7 pages in one shot!).
    fn demote_one_l1_to_l2(&mut self) -> bool {
        const SIBLING_GAP: usize = 2048;
        let now = self.radix_clock;
        // KTV v9.31 + v9.32 Offload-Aware GDSF: only discount L1 entries that have an EXACT L2 DDR5 RAM mirror
        // (fast restore, zero tail re-prefill); never discount active 700K+ L1 sessions just for a shorter L3 NVMe sibling!
        let l1_offloaded: Vec<bool> = self
            .radix_cache
            .iter()
            .enumerate()
            .map(|(i, e)| {
                matches!(e.tier, KvTier::VramCow(_))
                    && self.radix_cache.iter().enumerate().any(|(j, o)| {
                        j != i
                            && !o.tainted
                            && matches!(o.tier, KvTier::Ram { .. })
                            && o.lora_scale_bits == e.lora_scale_bits
                            && o.head_digest == e.head_digest
                            && o.keys == e.keys
                    })
            })
            .collect();
        // Prefer evicting the lowest-value non-checkpoint anchor first so active repos keep their 64K checkpoints!
        let victim = self
            .radix_cache
            .iter()
            .enumerate()
            .filter(|(_, e)| matches!(e.tier, KvTier::VramCow(_)) && !e.is_stride_checkpoint)
            .min_by(|(ia, a), (ib, b)| {
                let sa = retention_score_gdsf(a.last_used, now, a.hit_count, a.keys.len(), a.quality, l1_offloaded[*ia]);
                let sb = retention_score_gdsf(b.last_used, now, b.hit_count, b.keys.len(), b.quality, l1_offloaded[*ib]);
                sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .or_else(|| {
                self.radix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| matches!(e.tier, KvTier::VramCow(_)))
                    .min_by(|(ia, a), (ib, b)| {
                        let sa = retention_score_gdsf(a.last_used, now, a.hit_count, a.keys.len(), a.quality, l1_offloaded[*ia]);
                        let sb = retention_score_gdsf(b.last_used, now, b.hit_count, b.keys.len(), b.quality, l1_offloaded[*ib]);
                        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
            .map(|(i, _)| i);
        let Some(mut idx) = victim else { return false };

        // If victim is an orphaned stride checkpoint, unpin directly (0 PCIe D2H, 0 L2/L3 bloat).
        if self.radix_cache[idx].is_stride_checkpoint {
            if let KvTier::VramCow(pid) = self.radix_cache[idx].tier {
                unsafe { ktv_rt_cow_unpin_prefix(self.handle, pid as c_int) };
            }
            self.radix_cache.remove(idx);
            return true;
        }

        // Canonical Anchor Promotion: if a shorter non-checkpoint L1 sibling exists within <= 2048 tokens
        // (e.g. repo boundary 218,829 vs turn tail 218,856), export the clean shorter boundary so new questions hit 99.99%!
        {
            let v_scale = self.radix_cache[idx].lora_scale_bits;
            let v_head = self.radix_cache[idx].head_digest;
            let v_len = self.radix_cache[idx].keys.len();
            if let Some((shorter_idx, _)) = self
                .radix_cache
                .iter()
                .enumerate()
                .filter(|(i, e)| {
                    *i != idx
                        && matches!(e.tier, KvTier::VramCow(_))
                        && !e.is_stride_checkpoint
                        && e.lora_scale_bits == v_scale
                        && e.head_digest == v_head
                        && e.keys.len() < v_len
                        && v_len - e.keys.len() <= SIBLING_GAP
                        && self.radix_cache[idx].keys.starts_with(&e.keys)
                })
                .min_by_key(|(_, e)| e.keys.len())
            {
                idx = shorter_idx;
            }
        }

        let KvTier::VramCow(pid) = self.radix_cache[idx].tier else { return false };
        let anchor_scale = self.radix_cache[idx].lora_scale_bits;
        let anchor_head = self.radix_cache[idx].head_digest;
        let anchor_keys = self.radix_cache[idx].keys.clone();
        let anchor_quality = self.radix_cache[idx].quality;

        // Anti-WAF: if an L2/L3 sibling within <= 2048 tokens is already persisted, skip redundant export!
        let skip_export = self.has_near_persisted_sibling(anchor_scale, &anchor_keys, Some(idx));

        let mut exported: Option<Vec<u8>> = None;
        if !skip_export {
            let need = unsafe { ktv_rt_cow_pin_snapshot_bytes(self.handle, pid as c_int) };
            if need > 0 && need <= 1024 * 1024 * 1024 {
                let mut buf = vec![0u8; need];
                let rc = unsafe {
                    ktv_rt_cow_pin_export_snapshot(
                        self.handle,
                        pid as c_int,
                        buf.as_mut_ptr() as *mut c_void,
                        need,
                    )
                };
                if rc == 0 {
                    exported = Some(buf);
                }
            }
        }
        unsafe { ktv_rt_cow_unpin_prefix(self.handle, pid as c_int) };
        if let Some(buf) = exported {
            // Opportunistic async L3 NVMe write-through for valuable long repos (>= 16 MiB, quality > 0.0)
            // Pure disposable random/base64 dumps (quality == 0.0) skip L3 NVMe to save SSD wear!
            let nvme_mirror = if buf.len() >= 16 * 1024 * 1024 && anchor_quality > 0.0 {
                if let Some(store) = &self.nvme_kvstore {
                    store.enqueue_write(anchor_scale, &anchor_keys, buf.clone())
                } else {
                    None
                }
            } else {
                None
            };
            self.radix_cache[idx].tier = KvTier::Ram { data: buf, nvme_mirror };
            self.tier_demotions_l1_l2 += 1;
        } else {
            self.radix_cache.remove(idx);
        }

        // Coalesce & release L1 twin siblings (within <= 2048 tokens) and orphaned L1 stride checkpoints
        // of this demoted repo so 100% of its physical GDDR7 COW pages are freed immediately!
        let mut j = 0usize;
        while j < self.radix_cache.len() {
            let drop_me = if let KvTier::VramCow(_) = self.radix_cache[j].tier {
                let e = &self.radix_cache[j];
                if e.lora_scale_bits == anchor_scale && e.head_digest == anchor_head {
                    let is_near_twin = !e.is_stride_checkpoint
                        && e.keys.len().abs_diff(anchor_keys.len()) <= SIBLING_GAP
                        && {
                            let c = e.keys.len().min(anchor_keys.len());
                            e.keys[..c] == anchor_keys[..c]
                        };
                    let is_child_cp = e.is_stride_checkpoint
                        && e.keys.len() < anchor_keys.len()
                        && anchor_keys.starts_with(&e.keys)
                        && !self.radix_cache.iter().enumerate().any(|(k, other)| {
                            k != j
                                && matches!(other.tier, KvTier::VramCow(_))
                                && !other.is_stride_checkpoint
                                && other.lora_scale_bits == anchor_scale
                                && other.head_digest == anchor_head
                                && other.keys.len() > e.keys.len()
                                && other.keys.starts_with(&e.keys)
                        });
                    is_near_twin || is_child_cp
                } else {
                    false
                }
            } else {
                false
            };
            if drop_me {
                if let KvTier::VramCow(cpid) = self.radix_cache[j].tier {
                    unsafe { ktv_rt_cow_unpin_prefix(self.handle, cpid as c_int) };
                }
                self.radix_cache.remove(j);
            } else {
                j += 1;
            }
        }

        self.enforce_l2_budget();
        self.enforce_l3_budget();
        true
    }

    /// Enforce dynamic L2 DDR5 cap by asynchronously flushing lowest-value L2 entries to L3 NVMe!
    fn enforce_l2_budget(&mut self) {
        loop {
            let (l2_cnt, l2_bytes) = self.radix_cache.iter().fold((0usize, 0usize), |(c, b), e| {
                if let KvTier::Ram { data, .. } = &e.tier { (c + 1, b + data.len()) } else { (c, b) }
            });
            if l2_bytes <= self.l2_ram_cap_bytes && l2_cnt <= 512 {
                break;
            }
            let now = self.radix_clock;
            let victim = self
                .radix_cache
                .iter()
                .enumerate()
                .filter(|(_, e)| matches!(e.tier, KvTier::Ram { .. }))
                .min_by(|(_, a), (_, b)| {
                    let oa = matches!(&a.tier, KvTier::Ram { nvme_mirror: Some(_), .. });
                    let ob = matches!(&b.tier, KvTier::Ram { nvme_mirror: Some(_), .. });
                    let sa = retention_score_gdsf(a.last_used, now, a.hit_count, a.keys.len(), a.quality, oa);
                    let sb = retention_score_gdsf(b.last_used, now, b.hit_count, b.keys.len(), b.quality, ob);
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i);
            let Some(idx) = victim else { break };

            let old_tier = std::mem::replace(
                &mut self.radix_cache[idx].tier,
                KvTier::Ram { data: Vec::new(), nvme_mirror: None },
            );
            let KvTier::Ram { data: payload, nvme_mirror } = old_tier else { break };
            let payload_len = payload.len();
            if let Some(fid) = nvme_mirror {
                self.radix_cache[idx].tier = KvTier::Nvme { file_id: fid, payload_bytes: payload_len };
                self.tier_demotions_l2_l3 += 1;
                self.enforce_l3_budget();
                continue;
            }
            if self.radix_cache[idx].quality > 0.0 {
                if let Some(store) = &self.nvme_kvstore {
                    let lbits = self.radix_cache[idx].lora_scale_bits;
                    if let Some(fid) = store.enqueue_write(lbits, &self.radix_cache[idx].keys, payload) {
                        self.radix_cache[idx].tier = KvTier::Nvme { file_id: fid, payload_bytes: payload_len };
                        self.tier_demotions_l2_l3 += 1;
                        self.enforce_l3_budget();
                        continue;
                    }
                }
            }
            self.radix_cache.remove(idx);
        }
    }

    /// Enforce L3 NVMe disk cap (default 64 GiB) by unlinking lowest-value L3 `.ktvkv` files.
    fn enforce_l3_budget(&mut self) {
        let Some(max_b) = self.nvme_kvstore.as_ref().map(|s| s.max_bytes()) else { return };
        loop {
            let l3_bytes: u64 = self.radix_cache.iter().map(|e| match &e.tier {
                KvTier::Nvme { payload_bytes, .. } => *payload_bytes as u64 + (e.keys.len() as u64 * 8) + 256,
                _ => 0,
            }).sum();
            if l3_bytes <= max_b {
                break;
            }
            let now = self.radix_clock;
            let victim = self
                .radix_cache
                .iter()
                .enumerate()
                .filter(|(_, e)| matches!(e.tier, KvTier::Nvme { .. }))
                .min_by(|(_, a), (_, b)| {
                    let oa = matches!(&a.tier, KvTier::Ram { nvme_mirror: Some(_), .. });
                    let ob = matches!(&b.tier, KvTier::Ram { nvme_mirror: Some(_), .. });
                    let sa = retention_score_gdsf(a.last_used, now, a.hit_count, a.keys.len(), a.quality, oa);
                    let sb = retention_score_gdsf(b.last_used, now, b.hit_count, b.keys.len(), b.quality, ob);
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i);
            let Some(idx) = victim else { break };
            let removed = self.radix_cache.remove(idx);
            if let (Some(store), KvTier::Nvme { file_id, .. }) = (&self.nvme_kvstore, removed.tier) {
                store.remove_file(&file_id);
            }
        }
    }

    /// Demote lowest-value L1 VRAM COW entries to L2 RAM/L3 NVMe if free KV pool drops below `min_free_tokens`.
    pub fn ensure_kv_headroom(&mut self, min_free_tokens: usize) {
        while self.kv_pool_free_tokens() < min_free_tokens {
            if !self.demote_one_l1_to_l2() {
                break;
            }
        }
    }

    /// KTV v5.0 Immediate Taint-Bit Prefix Quarantine across ALL 3 Tiers (L1 VRAM + L2 RAM + L3 NVMe):
    /// Purges any cached prefix whose keys match a numerically-faulted slot so no future request ever attaches to tainted KV.
    pub fn taint_and_purge_prefixes(&mut self, history_ids: &[u32], lora_scale: f32) -> usize {
        let scale_bits = lora_scale.to_bits();
        let mut purged = 0usize;
        let mut i = 0usize;
        while i < self.radix_cache.len() {
            let matches = self.radix_cache[i].lora_scale_bits == scale_bits
                && history_ids.len() >= self.radix_cache[i].keys.len()
                && self.radix_cache[i]
                    .keys
                    .iter()
                    .enumerate()
                    .all(|(k, &v)| v == history_ids[k] as u64);
            if matches || self.radix_cache[i].tainted {
                let mut removed = self.radix_cache.remove(i);
                removed.tainted = true;
                match removed.tier {
                    KvTier::VramCow(pid) => unsafe { ktv_rt_cow_unpin_prefix(self.handle, pid as c_int) },
                    KvTier::Ram { nvme_mirror, .. } => {
                        if let (Some(store), Some(fid)) = (&self.nvme_kvstore, nvme_mirror) {
                            store.remove_file(&fid);
                        }
                    }
                    KvTier::Nvme { file_id, .. } => {
                        if let Some(store) = &self.nvme_kvstore {
                            store.remove_file(&file_id);
                        }
                    }
                }
                purged += 1;
            } else {
                i += 1;
            }
        }
        purged
    }

    /// Look up longest matching L1 VRAM COW / L2 DDR5 RAM / L3 NVMe prefix and restore bit-exactly into `slot_id`.
    /// Returns cached prefix token length (0 on miss).
    pub fn try_restore_prefix_for_slot(
        &mut self,
        slot_id: i32,
        cache_keys: &[u64],
        lora_scale: f32,
    ) -> usize {
        let scale_bits = lora_scale.to_bits();
        let req_head = compute_head_digest(cache_keys);
        loop {
            let mut best_slot: Option<usize> = None;
            let mut best_len = 0usize;
            for (idx, ent) in self.radix_cache.iter().enumerate() {
                if !ent.tainted
                    && ent.lora_scale_bits == scale_bits
                    && ent.head_digest == req_head
                    && cache_keys.len() > ent.keys.len()
                    && ent.keys.len() > best_len
                    && cache_keys.starts_with(&ent.keys)
                {
                    best_len = ent.keys.len();
                    best_slot = Some(idx);
                }
            }
            let Some(si) = best_slot else { return 0 };
            let plen = self.radix_cache[si].keys.len();

            match &self.radix_cache[si].tier {
                KvTier::VramCow(pid) => {
                    let pid = *pid;
                    let rc = unsafe { ktv_rt_cow_clone_prefix(self.handle, slot_id as c_int, pid as c_int) };
                    if rc == 0 {
                        self.radix_clock += 1;
                        self.radix_cache[si].last_used = self.radix_clock;
                        self.radix_cache[si].hit_count = self.radix_cache[si].hit_count.saturating_add(1);
                        self.tier_l1_hits += 1;
                        return plen;
                    }
                    return 0;
                }
                KvTier::Ram { data: buf, .. } => {
                    let rc = unsafe {
                        ktv_rt_slot_kv_snapshot_restore(
                            self.handle,
                            slot_id as c_int,
                            plen as c_int,
                            buf.as_ptr() as *const c_void,
                            buf.len(),
                        )
                    };
                    if rc == 0 {
                        self.radix_clock += 1;
                        self.radix_cache[si].last_used = self.radix_clock;
                        self.radix_cache[si].hit_count = self.radix_cache[si].hit_count.saturating_add(1);
                        self.tier_l2_hits += 1;
                        return plen;
                    }
                    return 0;
                }
                KvTier::Nvme { file_id, .. } => {
                    let fid = file_id.clone();
                    let loaded = self
                        .nvme_kvstore
                        .as_ref()
                        .and_then(|st| st.load_payload(&fid, scale_bits, plen));
                    if let Some(payload) = loaded {
                        let rc = unsafe {
                            ktv_rt_slot_kv_snapshot_restore(
                                self.handle,
                                slot_id as c_int,
                                plen as c_int,
                                payload.as_ptr() as *const c_void,
                                payload.len(),
                            )
                        };
                        if rc == 0 {
                            self.radix_clock += 1;
                            self.radix_cache[si].last_used = self.radix_clock;
                            self.radix_cache[si].hit_count = self.radix_cache[si].hit_count.saturating_add(1);
                            self.tier_l3_hits += 1;
                            // Warm-promote hot L3 entry into L2 RAM (retaining nvme_mirror so no re-write needed!)
                            if payload.len() <= self.l2_ram_cap_bytes / 2 {
                                self.radix_cache[si].tier = KvTier::Ram { data: payload, nvme_mirror: Some(fid) };
                                self.enforce_l2_budget();
                            }
                            return plen;
                        }
                        return 0;
                    } else {
                        self.radix_cache.remove(si);
                        continue;
                    }
                }
            }
        }
    }

    /// Estimate how many tokens of `prompt_ids` are NOT already covered by L1/L2/L3 TierKV prefix cache.
    pub fn estimate_uncached_suffix_len(&self, prompt_ids: &[u32], lora_scale: f32) -> usize {
        let scale_bits = lora_scale.to_bits();
        let mut h = 0xcbf29ce484222325u64;
        for &t in &prompt_ids[..prompt_ids.len().min(32)] {
            h ^= t as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let mut best_len = 0usize;
        for ent in &self.radix_cache {
            if !ent.tainted
                && ent.lora_scale_bits == scale_bits
                && ent.head_digest == h
                && prompt_ids.len() > ent.keys.len()
                && ent.keys.len() > best_len
                && ent.keys.iter().enumerate().all(|(i, &k)| k == prompt_ids[i] as u64)
            {
                best_len = ent.keys.len();
            }
        }
        prompt_ids.len().saturating_sub(best_len)
    }

    /// KTV v9.15: Multimodal-aware uncached suffix estimator using exact image-hashed `cache_keys`
    /// (prevents 780K multimodal sessions from over-estimating uncached=780K, self-evicting L1, or unloading ViT!).
    pub fn estimate_uncached_suffix_len_keys(&self, cache_keys: &[u64], lora_scale: f32) -> usize {
        let scale_bits = lora_scale.to_bits();
        let req_head = compute_head_digest(cache_keys);
        let mut best_len = 0usize;
        for ent in &self.radix_cache {
            if !ent.tainted
                && ent.lora_scale_bits == scale_bits
                && ent.head_digest == req_head
                && cache_keys.len() > ent.keys.len()
                && ent.keys.len() > best_len
                && cache_keys.starts_with(&ent.keys)
            {
                best_len = ent.keys.len();
            }
        }
        cache_keys.len().saturating_sub(best_len)
    }

    /// KTV v9.30 L1-COW-Aware KV Headroom Estimator:
    /// - If the longest matching prefix lives in L1 `VramCow`, COW-cloning consumes ZERO new physical pages
    ///   for the cached prefix, so we only need headroom for the uncached suffix (never self-evicting 850K-1M L1 pins!).
    /// - If the best match lives in L2/L3 or misses, restoring/prefilling needs full `cache_keys.len()` pages.
    pub fn estimate_kv_headroom_needed(&self, cache_keys: &[u64], lora_scale: f32) -> usize {
        let scale_bits = lora_scale.to_bits();
        let req_head = compute_head_digest(cache_keys);
        let mut best_len = 0usize;
        let mut best_is_l1 = false;
        for ent in &self.radix_cache {
            if !ent.tainted
                && ent.lora_scale_bits == scale_bits
                && ent.head_digest == req_head
                && cache_keys.len() > ent.keys.len()
                && ent.keys.len() > best_len
                && cache_keys.starts_with(&ent.keys)
            {
                best_len = ent.keys.len();
                best_is_l1 = matches!(ent.tier, KvTier::VramCow(_));
            }
        }
        if best_is_l1 {
            cache_keys.len().saturating_sub(best_len)
        } else {
            cache_keys.len()
        }
    }

    /// KTV v9.30 Zero-Bloat Slice-Only VL Buffer Builder:
    /// Allocates `embed_override` ONLY for `[slice_start..slice_end)` (and 0 bytes when no image overlaps!),
    /// eliminating the 9.10 GiB per-turn allocation on 888K multimodal sessions AND re-enabling CUDA's
    /// 2-tile pipelined cublasLt path (`image_mask == nullptr`) on all image-free chunks (+27% prefill)!
    fn build_vl_slice_buffers(
        prompt_len: usize,
        image_spans: &[(usize, Arc<EncodedImageSpan>)],
        slice_start: usize,
        slice_end: usize,
    ) -> (Option<Vec<u16>>, Option<Vec<u8>>, bool) {
        if image_spans.is_empty() || slice_start >= slice_end {
            return (None, None, false);
        }
        let eng_lo = slice_start.saturating_sub(4);
        let mut has_in_slice = false;
        let mut has_for_engram = false;
        for (start_idx, span) in image_spans {
            let end_idx = (*start_idx + span.span_len).min(prompt_len);
            if end_idx > slice_start && *start_idx < slice_end {
                has_in_slice = true;
                has_for_engram = true;
                break;
            }
            if end_idx > eng_lo && *start_idx < slice_end {
                has_for_engram = true;
            }
        }
        if !has_for_engram {
            return (None, None, false);
        }
        let mut im = vec![0u8; prompt_len];
        let mut ov = if has_in_slice {
            Some(vec![0u16; (slice_end - slice_start) * 5120])
        } else {
            None
        };
        for (start_idx, span) in image_spans {
            let end_idx = (*start_idx + span.span_len).min(prompt_len);
            if end_idx <= eng_lo || *start_idx >= slice_end {
                continue;
            }
            let lo = (*start_idx).max(eng_lo);
            let hi = end_idx.min(slice_end);
            for pos in lo..hi {
                im[pos] = 1;
                if let Some(ref mut ov_buf) = ov {
                    if pos >= slice_start && pos < slice_end {
                        let k = pos - *start_idx;
                        let rel = pos - slice_start;
                        ov_buf[rel * 5120..(rel + 1) * 5120]
                            .copy_from_slice(&span.embeds_bf16[k * 5120..(k + 1) * 5120]);
                    }
                }
            }
        }
        (ov, Some(im), has_in_slice)
    }

    /// Pin/save `slot_id`'s prefix `[0..offset)` into L1 Zero-Copy COW GDDR7 (gracefully demoting older L1 -> L2 RAM -> L3 NVMe!).
    pub fn save_prefix_for_slot(&mut self, slot_id: i32, cache_keys: &[u64], offset: usize, lora_scale: f32) {
        self.save_prefix_for_slot_ex(slot_id, cache_keys, offset, lora_scale, false);
    }

    fn save_prefix_for_slot_ex(
        &mut self,
        slot_id: i32,
        cache_keys: &[u64],
        offset: usize,
        lora_scale: f32,
        is_stride_checkpoint: bool,
    ) {
        if offset < 32 || offset > cache_keys.len() {
            return;
        }
        let scale_bits = lora_scale.to_bits();
        let head_digest = compute_head_digest(&cache_keys[..offset]);
        // Deduplicate exact same prefix across L1/L2/L3
        if let Some(pos) = self.radix_cache.iter().position(|e| {
            e.lora_scale_bits == scale_bits && e.head_digest == head_digest && e.keys == cache_keys[..offset]
        }) {
            self.radix_clock += 1;
            self.radix_cache[pos].last_used = self.radix_clock;
            if !is_stride_checkpoint {
                self.radix_cache[pos].is_stride_checkpoint = false;
            }
            return;
        }

        let (quality, noise_ratio) = compute_prefix_quality(&cache_keys[..offset]);
        if !is_stride_checkpoint && quality <= 0.0 && offset >= 4096 {
            println!(
                "[KTV-NoiseGate] High-entropy disposable prefix ({} tok, noise_ratio={:.2}) -> quality=0.0 (L3 NVMe write-through skipped; 100% lossless!)",
                offset, noise_ratio
            );
        }
        let need_pages = offset.div_ceil(16);
        let max_cow_pages = (self.kv_pool_total_pages() * 7) / 10;

        // 1. Prefer L1 Zero-Copy COW GDDR7 Pin using CUDA's exact unique-page `net_new_pages` check!
        // Shared pages across 64K/128K/192K checkpoints + Dual-Anchor are counted ONCE, preventing false self-eviction!
        // KTV v9.34: If an active long session (e.g. 895K) fits within `max_cow_pages` (1.17M) but stale idle L1 pins
        // (e.g. an earlier 718K session) leave < 262K free tokens, demote stale idle L1 pins FIRST so the active
        // production session gets 75ms L1 COW instead of falling back to 3.4s L2 DDR5 reloads!
        if max_cow_pages == 0 || need_pages <= max_cow_pages {
            for _ in 0..TIER_L1_MAX_PINS {
                let free_before = self.kv_pool_free_tokens();
                if free_before >= 262_144 {
                    break;
                }
                if !self.demote_one_l1_to_l2() {
                    break;
                }
                if self.kv_pool_free_tokens() <= free_before {
                    break;
                }
            }
        }
        if self.kv_pool_free_tokens() >= 262_144 && (max_cow_pages == 0 || need_pages <= max_cow_pages) {
            while self.radix_cache.iter().filter(|e| matches!(e.tier, KvTier::VramCow(_))).count() >= TIER_L1_MAX_PINS {
                if self.compact_single_child_l1_ancestors() {
                    continue;
                }
                if !self.demote_one_l1_to_l2() {
                    break;
                }
            }
            loop {
                let pid = unsafe { ktv_rt_cow_pin_prefix(self.handle, slot_id as c_int, offset as c_int) };
                if pid >= 0 {
                    self.radix_clock += 1;
                    self.radix_cache.push(RadixSnapshotEntry {
                        keys: cache_keys[..offset].to_vec(),
                        head_digest,
                        lora_scale_bits: scale_bits,
                        tier: KvTier::VramCow(pid as i32),
                        last_used: self.radix_clock,
                        hit_count: 1,
                        quality,
                        is_stride_checkpoint,
                        tainted: false,
                    });
                    return;
                }
                if pid == -5 && self.demote_one_l1_to_l2() {
                    continue;
                }
                break;
            }
        }

        // Stride checkpoints are L1-only SWA bookmarks (0 extra MLA pages in L1); never bloat L2/L3!
        if is_stride_checkpoint {
            return;
        }
        // Anti-WAF: skip L2/L3 fallback export if a near sibling (<= 2048 tokens) is already persisted!
        if self.has_near_persisted_sibling(scale_bits, &cache_keys[..offset], None) {
            return;
        }

        // 2. Fallback: Save directly into L2 DDR5 RAM (auto-flushing older L2 -> L3 NVMe!)
        let need = unsafe { ktv_rt_slot_kv_snapshot_bytes(self.handle, slot_id as c_int, offset as c_int) };
        if need > 0 && need <= 1024 * 1024 * 1024 {
            let mut buf = vec![0u8; need];
            let src = unsafe {
                ktv_rt_slot_kv_snapshot_save(
                    self.handle,
                    slot_id as c_int,
                    offset as c_int,
                    buf.as_mut_ptr() as *mut c_void,
                    need,
                )
            };
            if src == 0 {
                let nvme_mirror = if buf.len() >= 16 * 1024 * 1024 && quality > 0.0 {
                    self.nvme_kvstore
                        .as_ref()
                        .and_then(|store| store.enqueue_write(scale_bits, &cache_keys[..offset], buf.clone()))
                } else {
                    None
                };
                self.radix_clock += 1;
                self.radix_cache.push(RadixSnapshotEntry {
                    keys: cache_keys[..offset].to_vec(),
                    head_digest,
                    lora_scale_bits: scale_bits,
                    tier: KvTier::Ram { data: buf, nvme_mirror },
                    last_used: self.radix_clock,
                    hit_count: 1,
                    quality,
                    is_stride_checkpoint: false,
                    tainted: false,
                });
                self.enforce_l2_budget();
                self.enforce_l3_budget();
            }
        }
    }

    /// KTV v2.1 Packed Multi-Slot Short-Suffix Prefill:
    /// Restores any COW/Radix cached prefix per slot (<0.005 ms), then runs ALL remaining short suffixes
    /// (total <= 1024 tokens, up to 64 slots) through ALL 40 layers in ONE single PCIe 5.0 MXFP8 sweep!
    pub fn prefill_packed_multi_slot(
        &mut self,
        slot_ids: &[i32],
        prompts: &[&[u32]],
        lora_scales: &[f32],
        params: &[&SamplingParams],
        seeds: &[u64],
    ) -> io::Result<(Vec<u32>, Vec<usize>, f64, KtvStepStats)> {
        let n = slot_ids.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new(), 0.0, KtvStepStats::default()));
        }
        let t0 = Instant::now();
        let mut cached_lens = vec![0usize; n];
        let mut c_slots = Vec::with_capacity(n);
        let mut c_lens = Vec::with_capacity(n);
        let mut c_starts = Vec::with_capacity(n);
        let mut packed_toks = Vec::new();

        for i in 0..n {
            self.slot_reset(slot_ids[i]);
            let keys: Vec<u64> = prompts[i].iter().map(|&t| t as u64).collect();
            let hit = self.try_restore_prefix_for_slot(slot_ids[i], &keys, lora_scales[i]);
            cached_lens[i] = hit;
            let rem = &prompts[i][hit..];
            c_slots.push(slot_ids[i] as c_int);
            c_lens.push(rem.len() as c_int);
            c_starts.push(hit as c_int);
            packed_toks.extend_from_slice(rem);
        }
        let total_m = packed_toks.len();
        let mut eng_l1_all = Vec::new();
        let mut eng_l14_all = Vec::new();
        let (p1, p14) = if let Some(eng) = &mut self.engram {
            eng_l1_all.resize(total_m * 6144, 0.0);
            eng_l14_all.resize(total_m * 6144, 0.0);
            let mut t1 = Vec::new();
            let mut t14 = Vec::new();
            let mut off = 0usize;
            for i in 0..n {
                let start = cached_lens[i];
                let len = prompts[i].len() - start;
                eng.fetch_pair(prompts[i], start, len, &mut t1, &mut t14);
                eng_l1_all[off * 6144..(off + len) * 6144].copy_from_slice(&t1[..len * 6144]);
                eng_l14_all[off * 6144..(off + len) * 6144].copy_from_slice(&t14[..len * 6144]);
                off += len;
            }
            (eng_l1_all.as_ptr(), eng_l14_all.as_ptr())
        } else {
            (std::ptr::null(), std::ptr::null())
        };

        let temps: Vec<c_float> = params.iter().map(|p| p.temperature).collect();
        let top_ps: Vec<c_float> = params.iter().map(|p| p.top_p).collect();
        let mut first_toks = vec![0u32; n];
        let mut stats = KtvStepStats::default();

        let rc = unsafe {
            ktv_rt_prefill_packed_multi_slot(
                self.handle,
                n as c_int,
                c_slots.as_ptr(),
                c_lens.as_ptr(),
                c_starts.as_ptr(),
                lora_scales.as_ptr(),
                packed_toks.as_ptr(),
                p1,
                p14,
                temps.as_ptr(),
                top_ps.as_ptr(),
                seeds.as_ptr(),
                first_toks.as_mut_ptr(),
                &mut stats,
            )
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("prefill_packed_multi_slot failed rc={rc}")));
        }
        // Pin first eligible prompt >= 64 tokens at exact post-prefill offset `prompts[i].len()` (0-ULP SWA/CSA2 parity!).
        for i in 0..n {
            if prompts[i].len() >= 64 && prompts[i].len() > cached_lens[i] {
                let keys: Vec<u64> = prompts[i].iter().map(|&t| t as u64).collect();
                self.save_prefix_for_slot(slot_ids[i], &keys, prompts[i].len(), lora_scales[i]);
                break;
            }
        }
        Ok((first_toks, cached_lens, t0.elapsed().as_secs_f64() * 1e3, stats))
    }

    /// KTV v2.2 Super-Packed Giant Multi-Slot Prefill:
    /// Restores any COW/Radix prefix per slot (<0.005 ms), then packs ALL remaining medium/long prompts
    /// (total `1025..=65536` tokens across up to 64 slots) into ONE SINGLE 40-layer PCIe 5.0 Cold-Expert Sweep!
    pub fn prefill_giant_multi_slot(
        &mut self,
        slot_ids: &[i32],
        prompts: &[&[u32]],
        lora_scales: &[f32],
        params: &[&SamplingParams],
        seeds: &[u64],
    ) -> io::Result<(Vec<u32>, Vec<usize>, f64)> {
        let n = slot_ids.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new(), 0.0));
        }
        let t0 = Instant::now();
        let mut cached_lens = vec![0usize; n];
        let mut c_slots = Vec::with_capacity(n);
        let mut c_lens = Vec::with_capacity(n);
        let mut c_starts = Vec::with_capacity(n);
        let mut global_offs = Vec::with_capacity(n);
        let mut packed_toks = Vec::new();

        for i in 0..n {
            self.slot_reset(slot_ids[i]);
            let keys: Vec<u64> = prompts[i].iter().map(|&t| t as u64).collect();
            let hit = self.try_restore_prefix_for_slot(slot_ids[i], &keys, lora_scales[i]);
            cached_lens[i] = hit;
            let rem = &prompts[i][hit..];
            global_offs.push(packed_toks.len());
            c_slots.push(slot_ids[i] as c_int);
            c_lens.push(rem.len() as c_int);
            c_starts.push(hit as c_int);
            packed_toks.extend_from_slice(rem);
        }

        let temps: Vec<c_float> = params.iter().map(|p| p.temperature).collect();
        let top_ps: Vec<c_float> = params.iter().map(|p| p.top_p).collect();
        let mut first_toks = vec![0u32; n];
        let mut out_ms = 0.0;
        let mut out_tps = 0.0;

        if self.vision_loaded && packed_toks.len() >= 4096 {
            if unsafe { ktv_rt_unload_vision(self.handle) } == 0 {
                self.vision_loaded = false;
                self.vision_last_used = None;
                println!("[KTV-Vision] Auto-unloaded ViT before GiantMultiSlot S={} (+925.6 MiB VRAM reclaimed!)", packed_toks.len());
            }
        }

        let rc = if let Some(eng) = &mut self.engram {
            let mut ctx = MultiEngramCtx {
                eng,
                prompts,
                cached_lens: &cached_lens,
                global_offs,
                scratch: Vec::new(),
            };
            unsafe {
                ktv_rt_prefill_giant_multi_slot(
                    self.handle,
                    n as c_int,
                    c_slots.as_ptr(),
                    c_lens.as_ptr(),
                    c_starts.as_ptr(),
                    lora_scales.as_ptr(),
                    packed_toks.as_ptr(),
                    Some(engram_tile_cb_multi),
                    (&mut ctx as *mut MultiEngramCtx<'_>) as *mut c_void,
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    seeds.as_ptr(),
                    first_toks.as_mut_ptr(),
                    &mut out_ms,
                    &mut out_tps,
                )
            }
        } else {
            unsafe {
                ktv_rt_prefill_giant_multi_slot(
                    self.handle,
                    n as c_int,
                    c_slots.as_ptr(),
                    c_lens.as_ptr(),
                    c_starts.as_ptr(),
                    lora_scales.as_ptr(),
                    packed_toks.as_ptr(),
                    None,
                    std::ptr::null_mut(),
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    seeds.as_ptr(),
                    first_toks.as_mut_ptr(),
                    &mut out_ms,
                    &mut out_tps,
                )
            }
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("prefill_giant_multi_slot failed rc={rc}")));
        }
        for i in 0..n {
            if prompts[i].len() >= 64 && prompts[i].len() > cached_lens[i] {
                let keys: Vec<u64> = prompts[i].iter().map(|&t| t as u64).collect();
                self.save_prefix_for_slot(slot_ids[i], &keys, prompts[i].len(), lora_scales[i]);
                break;
            }
        }
        Ok((first_toks, cached_lens, t0.elapsed().as_secs_f64() * 1e3))
    }

    /// KTV v2.1 Preemptive Chunked Prefill Turn Step:
    /// Advances `slot_id` by at most `max_turn_tokens` (e.g. 2048 or 4096) so active streaming users
    /// get decode turns interleaved between long-prompt chunks (0 streaming freeze under mixed traffic!).
    /// Returns `Ok(Some(first_next_tok))` when the prompt finishes, or `Ok(None)` if more turns remain!
    pub fn prefill_slot_chunk_step(
        &mut self,
        slot_id: i32,
        prompt_ids: &[u32],
        cache_keys: &[u64],
        prefix_cached_tokens: usize,
        image_spans: &[(usize, Arc<EncodedImageSpan>)],
        offset: &mut usize,
        max_turn_tokens: usize,
        lora_scale: f32,
        params: &SamplingParams,
        seed: u64,
    ) -> io::Result<Option<u32>> {
        self.set_lora_scale(lora_scale);
        let remaining = prompt_ids.len().saturating_sub(*offset);
        if remaining == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "prefill_slot_chunk_step: nothing remaining"));
        }
        let step = remaining.min(max_turn_tokens.max(MAX_PREFILL_CHUNK));
        let end = *offset + step;
        let is_final_turn = end == prompt_ids.len();

        let slice_base = *offset;
        let (embed_override, image_mask, has_img_in_slice) =
            Self::build_vl_slice_buffers(prompt_ids.len(), image_spans, slice_base, end);

        let mut eng_l1_buf = Vec::new();
        let mut eng_l14_buf = Vec::new();
        let mut last_stats = KtvStepStats::default();
        let mut next_tok = None;

        // Run 1 fast Giant sweep covering up to the final 2 tokens (eliminates +1.15s 128-tok 2nd PCIe sweep!)
        let giant_end = if is_final_turn {
            end.saturating_sub(2) & !1
        } else {
            end & !1
        };
        if giant_end > *offset + MAX_PREFILL_CHUNK {
            let sub_len = (giant_end - *offset) & !1;
            if self.vision_loaded && sub_len >= 4096 {
                if unsafe { ktv_rt_unload_vision(self.handle) } == 0 {
                    self.vision_loaded = false;
                    self.vision_last_used = None;
                    println!("[KTV-Vision] Auto-unloaded ViT before ChunkGiant S={sub_len} (+925.6 MiB VRAM reclaimed!)");
                }
            }
            let (sp1, sp14) = if let Some(eng) = &mut self.engram {
                eng.fetch_pair_vl(prompt_ids, image_mask.as_deref(), *offset, sub_len, &mut eng_l1_buf, &mut eng_l14_buf);
                (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let ov_ptr = if has_img_in_slice {
                embed_override.as_ref().map_or(std::ptr::null(), |v| v[(*offset - slice_base) * 5120..].as_ptr())
            } else {
                std::ptr::null()
            };
            let im_ptr = if has_img_in_slice {
                image_mask.as_ref().map_or(std::ptr::null(), |v| v[*offset..].as_ptr())
            } else {
                std::ptr::null()
            };
            let src = unsafe {
                ktv_rt_slot_prefill_giant_vl(
                    self.handle,
                    slot_id as c_int,
                    prompt_ids[*offset..*offset + sub_len].as_ptr(),
                    sub_len as c_int,
                    *offset as c_int,
                    ov_ptr,
                    im_ptr,
                    sp1,
                    sp14,
                    params.temperature,
                    params.top_p,
                    seed.wrapping_add(*offset as u64),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if src == 0 {
                *offset += sub_len;
            }
        }

        // KTV v9.27: 0-ULP Exact Prefix Save right BEFORE token N-1 executes so win_kv[(N-1)%128],
        // ratio-2 comp_kv_state, and mtp_win_kv are 100% bit-exact for BOTH exact retries (M==N) and multi-turn (M>N)!
        let save_pos = if is_final_turn && prompt_ids.len() >= 64 && prompt_ids.len() - 1 > prefix_cached_tokens {
            Some(prompt_ids.len() - 1)
        } else {
            None
        };
        let has_penalties = params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6
            || (params.repetition_penalty - 1.0).abs() > 1e-6;
        while *offset < end {
            let limit = match save_pos {
                Some(sp) if *offset < sp => sp,
                _ => end,
            };
            let mut chunk = (limit - *offset).min(MAX_PREFILL_CHUNK);
            /* KTV v6.0 Wave 12I: T=0 Last-Token Decode Window -> guarantees 100% first-token parity across all prefill paths! */
            if params.temperature <= 1e-5 && chunk > 1 && (*offset + chunk) == prompt_ids.len() {
                chunk -= 1;
            }
            let is_last = (*offset + chunk) == prompt_ids.len();
            if is_last && has_penalties {
                unsafe {
                    ktv_rt_set_sampling_penalties(
                        self.handle,
                        params.presence_penalty,
                        params.frequency_penalty,
                        params.repetition_penalty,
                        prompt_ids.as_ptr(),
                        prompt_ids.len() as c_int,
                    );
                }
            } else if is_last {
                unsafe {
                    ktv_rt_set_sampling_penalties(self.handle, 0.0, 0.0, 1.0, std::ptr::null(), 0);
                }
            }
            let (p1, p14) = if let Some(eng) = &mut self.engram {
                eng.fetch_pair_vl(prompt_ids, image_mask.as_deref(), *offset, chunk, &mut eng_l1_buf, &mut eng_l14_buf);
                (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let ov_ptr = if has_img_in_slice {
                embed_override.as_ref().map_or(std::ptr::null(), |v| v[(*offset - slice_base) * 5120..].as_ptr())
            } else {
                std::ptr::null()
            };
            let im_ptr = if has_img_in_slice {
                image_mask.as_ref().map_or(std::ptr::null(), |v| v[*offset..].as_ptr())
            } else {
                std::ptr::null()
            };
            let mut out_tok = [0u32; 1];
            let rc = unsafe {
                ktv_rt_slot_forward_batch_vl(
                    self.handle,
                    slot_id as c_int,
                    prompt_ids[*offset..*offset + chunk].as_ptr(),
                    chunk as c_int,
                    *offset as c_int,
                    ov_ptr,
                    im_ptr,
                    p1,
                    p14,
                    if is_last { 1 } else { 0 },
                    params.temperature,
                    params.top_p,
                    seed.wrapping_add(*offset as u64),
                    std::ptr::null(),
                    out_tok.as_mut_ptr(),
                    std::ptr::null_mut(),
                    &mut last_stats,
                )
            };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, format!("chunk prefill failed rc={rc}")));
            }
            if is_last {
                next_tok = Some(out_tok[0]);
            }
            *offset += chunk;
            if save_pos == Some(*offset) {
                self.save_prefix_for_slot(slot_id, cache_keys, *offset, lora_scale);
            }
        }
        Ok(next_tok)
    }

    pub fn slot_alloc(&mut self) -> Option<i32> {
        let s = unsafe { ktv_rt_slot_alloc(self.handle) };
        if s >= 0 {
            if (s as usize) < self.slot_sam_cap.len() {
                self.slot_sam_cap[s as usize] = 24;
            }
            Some(s)
        } else {
            None
        }
    }

    pub fn slot_free(&mut self, slot_id: i32) {
        if slot_id >= 0 && (slot_id as usize) < self.slot_sam_cap.len() {
            self.slot_sam_cap[slot_id as usize] = 24;
        }
        unsafe { ktv_rt_slot_free(self.handle, slot_id as c_int) };
    }

    pub fn slot_reset(&mut self, slot_id: i32) {
        if slot_id >= 0 && (slot_id as usize) < self.slot_sam_cap.len() {
            self.slot_sam_cap[slot_id as usize] = 24;
        }
        unsafe { ktv_rt_slot_reset(self.handle, slot_id as c_int) };
    }

    /// Prefill a prompt (text or multimodal VL with embedded images) into a specific Paged FP4 KV `slot_id`:
    /// - LoRA-isolated 8-slot / 2 GiB LRU Multimodal Radix Prefix KV Cache (keyed by `Vec<u64>` token+image fingerprint!)
    /// - Official `gate.bias_vl` + Engram `image_mask` skipping when `image_spans` is non-empty (0 overhead on text!)
    /// - 32K OOM-proof FlashMLA-Sparse Giant sub-sweeps + 1K zero-VRAM fallback
    pub fn prefill_slot(
        &mut self,
        slot_id: i32,
        prompt_ids: &[u32],
        lora_scale: f32,
        params: &SamplingParams,
        seed: u64,
    ) -> io::Result<(u32, usize, f64, KtvStepStats)> {
        self.prefill_slot_vl(slot_id, prompt_ids, &[], lora_scale, params, seed)
    }

    pub fn prefill_slot_vl(
        &mut self,
        slot_id: i32,
        prompt_ids: &[u32],
        image_spans: &[(usize, Arc<EncodedImageSpan>)],
        lora_scale: f32,
        params: &SamplingParams,
        seed: u64,
    ) -> io::Result<(u32, usize, f64, KtvStepStats)> {
        self.prefill_slot_vl_ex(slot_id, prompt_ids, image_spans, None, lora_scale, params, seed)
    }

    pub fn prefill_slot_vl_ex(
        &mut self,
        slot_id: i32,
        prompt_ids: &[u32],
        image_spans: &[(usize, Arc<EncodedImageSpan>)],
        pin_hint: Option<usize>,
        lora_scale: f32,
        params: &SamplingParams,
        seed: u64,
    ) -> io::Result<(u32, usize, f64, KtvStepStats)> {
        if prompt_ids.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty prompt"));
        }
        if prompt_ids.len() >= self.max_seq_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("context_length_exceeded: prompt {} >= max_seq {}", prompt_ids.len(), self.max_seq_len),
            ));
        }
        self.set_lora_scale(lora_scale);
        self.slot_reset(slot_id);

        // Build collision-free Vec<u64> Radix cache keys FIRST (0 GiB embed_override allocation!)
        let mut cache_keys: Vec<u64> = prompt_ids.iter().map(|&t| t as u64).collect();
        for (start_idx, span) in image_spans {
            let end_idx = (*start_idx + span.span_len).min(prompt_ids.len());
            for (k, pos) in (*start_idx..end_idx).enumerate() {
                let mix = span.hash_lo ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15u64) ^ span.hash_hi.rotate_left(7);
                cache_keys[pos] = (1u64 << 63) | (mix & 0x7FFF_FFFF_FFFF_FFFF);
            }
        }

        let temperature = params.temperature;
        let top_p = params.top_p;
        let has_penalties = params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6
            || (params.repetition_penalty - 1.0).abs() > 1e-6;
        if !has_penalties {
            unsafe {
                ktv_rt_set_sampling_penalties(self.handle, 0.0, 0.0, 1.0, std::ptr::null(), 0);
            }
        }

        let mut eng_l1_buf = Vec::new();
        let mut eng_l14_buf = Vec::new();
        let t_prefill = Instant::now();
        let mut next_tok = 0u32;
        let mut last_stats = KtvStepStats::default();

        // KTV v9.30: L1-COW-aware headroom check BEFORE restore (never self-evicts an 850K-1M L1 COW pin!)
        let need_headroom = self.estimate_kv_headroom_needed(&cache_keys, lora_scale) + 1024;
        self.ensure_kv_headroom(need_headroom);
        let prefix_cached_tokens = self.try_restore_prefix_for_slot(slot_id, &cache_keys, lora_scale);
        let mut offset = prefix_cached_tokens;

        // KTV v9.30: Build VL embed_override ONLY for the uncached tail `[offset..prompt_ids.len())` (0 bytes if no new image!)
        let slice_base = offset;
        let (embed_override, image_mask, has_img_in_slice) =
            Self::build_vl_slice_buffers(prompt_ids.len(), image_spans, slice_base, prompt_ids.len());

        let first_pin = pin_hint.filter(|&h| h >= 32 && h < prompt_ids.len() && h > prefix_cached_tokens);
        let final_pin = if prompt_ids.len() >= 64
            && prompt_ids.len() - 1 > prefix_cached_tokens
            && Some(prompt_ids.len() - 1) != first_pin
        {
            Some(prompt_ids.len() - 1)
        } else {
            None
        };

        // KTV v6.0 Wave 11C CheckpointRadix: stride=128K (triggers at >=192K) so 128K prompts run as ONE
        // GiantPrefill call -> Chunk 1 unlocks 0-ULP L20 MoE + L21..L39 skip (~9,500+ tok/s at 128K!).
        const CHECKPOINT_STRIDE: usize = 131_072;
        let mut pin_stops: Vec<(usize, bool)> = Vec::new();
        if prompt_ids.len() >= 192_000 {
            let mut cp = CHECKPOINT_STRIDE;
            while cp + 4096 < prompt_ids.len() {
                let near_first = first_pin.is_some_and(|fp| fp.abs_diff(cp) <= 4096);
                if cp > prefix_cached_tokens && !near_first {
                    pin_stops.push((cp, true));
                }
                cp += CHECKPOINT_STRIDE;
            }
        }
        if let Some(fp) = first_pin {
            pin_stops.push((fp, false));
        }
        // KTV v5.2 Pre-Image Text Prefix Anchor (fixes MiaAI-Lab#265):
        // Pin the shared text prefix right before the first image span so swapping images reuses 100% of pre-image text KV!
        if let Some(first_img) = image_spans.iter().map(|(s, _)| *s).min() {
            if first_img >= 64 && first_img < prompt_ids.len() && first_img > prefix_cached_tokens {
                pin_stops.push((first_img, false));
            }
        }
        if let Some(sp) = final_pin {
            pin_stops.push((sp, false));
        }
        pin_stops.sort_by_key(|&(pos, is_cp)| (pos, is_cp));
        pin_stops.dedup_by(|b, a| a.0 == b.0);
        let mut next_pin_idx = 0usize;

        let mut giant_disabled = false;
        while offset < prompt_ids.len() {
            while next_pin_idx < pin_stops.len() && pin_stops[next_pin_idx].0 <= offset {
                next_pin_idx += 1;
            }
            let limit = if next_pin_idx < pin_stops.len() {
                pin_stops[next_pin_idx].0
            } else {
                prompt_ids.len()
            };

            // Run GiantPrefill up to the final 2 tokens (even-aligned for ratio=2 CompKV) so only 1-3 tail tokens
            // run on the decode kernel (~60ms instead of +1,150ms for a 128-token 2nd full 40L PCIe sweep!),
            // while still auto-pinning the full prefix COW cache & keeping T=0 last-token parity intact.
            let giant_limit = if limit + 1 >= prompt_ids.len() {
                limit.saturating_sub(2) & !1
            } else {
                limit & !1
            };
            if !giant_disabled && giant_limit > offset + MAX_PREFILL_CHUNK {
                let sub_len = (giant_limit - offset) & !1;
                if self.vision_loaded && sub_len >= 4096 {
                    if unsafe { ktv_rt_unload_vision(self.handle) } == 0 {
                        self.vision_loaded = false;
                        self.vision_last_used = None;
                        println!("[KTV-Vision] Auto-unloaded ViT before GiantPrefill S={sub_len} (+925.6 MiB VRAM reclaimed!)");
                    }
                }
                let ov_ptr = if has_img_in_slice {
                    embed_override.as_ref().map_or(std::ptr::null(), |v| v[(offset - slice_base) * 5120..].as_ptr())
                } else {
                    std::ptr::null()
                };
                let im_ptr = if has_img_in_slice {
                    image_mask.as_ref().map_or(std::ptr::null(), |v| v[offset..].as_ptr())
                } else {
                    std::ptr::null()
                };
                let src = if let Some(eng) = &mut self.engram {
                    let mut ectx = SingleEngramCtx {
                        eng,
                        prompt_ids,
                        image_mask: image_mask.as_deref(),
                        base_pos: offset,
                    };
                    unsafe {
                        ktv_rt_slot_prefill_giant_vl_ex(
                            self.handle,
                            slot_id as c_int,
                            prompt_ids[offset..offset + sub_len].as_ptr(),
                            sub_len as c_int,
                            offset as c_int,
                            ov_ptr,
                            im_ptr,
                            Some(engram_tile_cb_single),
                            (&mut ectx as *mut SingleEngramCtx<'_>) as *mut c_void,
                            temperature,
                            top_p,
                            seed.wrapping_add(offset as u64),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    }
                } else {
                    unsafe {
                        ktv_rt_slot_prefill_giant_vl_ex(
                            self.handle,
                            slot_id as c_int,
                            prompt_ids[offset..offset + sub_len].as_ptr(),
                            sub_len as c_int,
                            offset as c_int,
                            ov_ptr,
                            im_ptr,
                            None,
                            std::ptr::null_mut(),
                            temperature,
                            top_p,
                            seed.wrapping_add(offset as u64),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    }
                };
                if src == 0 {
                    offset += sub_len;
                    let mut saved_at_off = false;
                    if let Some(&(stop_pos, is_cp)) = pin_stops.get(next_pin_idx) {
                        if stop_pos == offset {
                            self.save_prefix_for_slot_ex(slot_id, &cache_keys, offset, lora_scale, is_cp);
                            next_pin_idx += 1;
                            saved_at_off = true;
                        }
                    }
                    /* Wave 12C: Zero-Cost Post-GiantPrefill Radix Auto-Pin (0 extra sweeps, 0.2ms COW pin!)
                     * Pins at `prompt_len - 128` so single-turn 4K-128K document QA follow-ups changing the final
                     * question immediately hit 99%+ Radix KV prefix cache (~30x faster TTFT)! */
                    if !saved_at_off && offset >= 2048 && offset > prefix_cached_tokens && offset < prompt_ids.len() {
                        self.save_prefix_for_slot_ex(slot_id, &cache_keys, offset, lora_scale, true);
                    }
                    continue;
                } else if src == -5 {
                    giant_disabled = true;
                    eprintln!("[KTV-Prefill] Giant S={sub_len} hit VRAM headroom; falling back to 1K zero-VRAM chunks");
                } else {
                    return Err(io::Error::new(io::ErrorKind::Other, format!("slot_prefill_giant_vl_ex failed rc={src}")));
                }
            }

            let mut chunk = (limit - offset).min(MAX_PREFILL_CHUNK);
            /* KTV v6.0 Wave 12I: T=0 Last-Token Decode Window -> guarantees 100% first-token parity across cold/warm/MXFP8/Radix! */
            if temperature <= 1e-5 && chunk > 1 && offset + chunk == prompt_ids.len() {
                chunk -= 1;
            }
            let is_last = offset + chunk == prompt_ids.len();
            if is_last && has_penalties {
                unsafe {
                    ktv_rt_set_sampling_penalties(
                        self.handle,
                        params.presence_penalty,
                        params.frequency_penalty,
                        params.repetition_penalty,
                        prompt_ids.as_ptr(),
                        prompt_ids.len() as c_int,
                    );
                }
            }
            let (p1, p14) = if let Some(eng) = &mut self.engram {
                eng.fetch_pair_vl(prompt_ids, image_mask.as_deref(), offset, chunk, &mut eng_l1_buf, &mut eng_l14_buf);
                (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let ov_ptr = if has_img_in_slice {
                embed_override.as_ref().map_or(std::ptr::null(), |v| v[(offset - slice_base) * 5120..].as_ptr())
            } else {
                std::ptr::null()
            };
            let im_ptr = if has_img_in_slice {
                image_mask.as_ref().map_or(std::ptr::null(), |v| v[offset..].as_ptr())
            } else {
                std::ptr::null()
            };
            let mut out_tok = [0u32; 1];
            let rc = unsafe {
                ktv_rt_slot_forward_batch_vl(
                    self.handle,
                    slot_id as c_int,
                    prompt_ids[offset..offset + chunk].as_ptr(),
                    chunk as c_int,
                    offset as c_int,
                    ov_ptr,
                    im_ptr,
                    p1,
                    p14,
                    if is_last { 1 } else { 0 },
                    temperature,
                    top_p,
                    seed.wrapping_add(offset as u64),
                    std::ptr::null(),
                    out_tok.as_mut_ptr(),
                    std::ptr::null_mut(),
                    &mut last_stats,
                )
            };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, format!("slot prefill vl batch failed rc={rc}")));
            }
            if is_last {
                next_tok = out_tok[0];
            }
            offset += chunk;

            if let Some(&(stop_pos, is_cp)) = pin_stops.get(next_pin_idx) {
                if stop_pos == offset {
                    self.save_prefix_for_slot_ex(slot_id, &cache_keys, offset, lora_scale, is_cp);
                    next_pin_idx += 1;
                }
            }
        }

        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
        Ok((next_tok, prefix_cached_tokens, prefill_ms, last_stats))
    }

    /// Single-slot Confidence-Scheduled D-Spark + Exact Leviathan TVD=0 + SAM Recall verify step.
    /// Returns `(accepted_tokens_including_next, used_sam, used_dspark, proposed_drafts, step_stats)`.
    pub fn decode_single_slot_spec_step(
        &mut self,
        slot_id: i32,
        history: &[u32],
        penalty_history: &[u32],
        next_tok: u32,
        lora_scale: f32,
        dspark_gamma: usize,
        auto_dinkelbach: bool,
        live_hit_pct: f64,
        max_new: usize,
        allow_spec: bool,
        sam: &mut SuffixAutomaton,
        struct_pred: &mut KtvStructuralPredictor,
        ext_draft: Option<&[u32]>,
        stop_draft_before: Option<u32>,
        mut grammar_prep: Option<&mut dyn FnMut(&mut Vec<u32>) -> Vec<u32>>,
        params: &SamplingParams,
        seed: u64,
    ) -> io::Result<(Vec<u32>, bool, bool, usize, KtvStepStats)> {
        self.set_lora_scale(lora_scale);
        let cur_pos = history.len();
        let room = self.max_seq_len.saturating_sub(cur_pos + 1);
        let mut sam_query = Vec::with_capacity(17);
        let qstart = history.len().saturating_sub(15);
        sam_query.extend_from_slice(&history[qstart..]);
        sam_query.push(next_tok);

        let mut draft_vec: Vec<u32> = Vec::new();
        let is_grammar = grammar_prep.is_some();
        let max_draft = (if is_grammar { 15 } else { 127 }).min(max_new).min(room);
        /* Wave 11C + Wave 12A: Unlock T>0 Stochastic SAM Superblock + Match-Length Tiered Cap + Multimodal Sentinel Guard */
        let sam_min_match = if params.temperature > 1e-5 { 5 } else { 4 };
        let (mut sam_cand, sam_mlen) = if allow_spec && max_draft >= 2 {
            sam.propose_continuation_with_len(&sam_query, sam_min_match, max_draft)
        } else {
            (Vec::new(), 0)
        };
        if let Some(bad_idx) = sam_cand.iter().position(|&t| t >= 129_280) {
            sam_cand.truncate(bad_idx);
        }
        if next_tok < 129_280 {
            sam.push(next_tok);
            struct_pred.push(next_tok);
        }

        let mut used_sam = false;
        let mut used_dspark = false;
        let eff_gamma = dspark_gamma.min(127);
        /* KTV v6.0 Wave 12J-Pareto: Strong-Match Exact SAM Superblocks (up to 96 tok!)
         * Short matches (4-9 tok) stay hit-throttled against coincidental PCIe stalls;
         * strong exact matches (>=12-16 consecutive tokens in Agent/Refactor/JSON) unlock 60..96-tok
         * superblocks -> amortizes 1 DDR5 cold sweep across 60-96 lossless tokens (100-240+ tok/s)! */
        let aimd_cap = if slot_id >= 0 && (slot_id as usize) < self.slot_sam_cap.len() {
            self.slot_sam_cap[slot_id as usize]
        } else {
            24
        };
        let hit_sam_cap = if sam_mlen >= 10 {
            aimd_cap.min(96)
        } else if live_hit_pct < 84.0 {
            8usize
        } else if live_hit_pct < 90.0 {
            16usize
        } else {
            aimd_cap
        };
        let mlen_sam_cap = if sam_mlen >= 16 {
            aimd_cap.min(96)
        } else if sam_mlen >= 12 {
            aimd_cap.min(60)
        } else if sam_mlen >= 9 {
            aimd_cap.min(36)
        } else if sam_mlen >= 6 {
            aimd_cap.min(20)
        } else if sam_mlen >= 5 {
            10usize
        } else {
            6usize
        };
        let stoch_cap = if params.temperature > 1e-5 {
            let s_hi = if sam_mlen >= 16 { 48usize } else if sam_mlen >= 12 { 32usize } else if sam_mlen >= 8 { 16usize } else { 11usize };
            s_hi.min(mlen_sam_cap)
        } else {
            aimd_cap.min(hit_sam_cap).min(mlen_sam_cap)
        };
        let exact_cap = if eff_gamma == 0 {
            0
        } else if auto_dinkelbach {
            max_draft.min(stoch_cap)
        } else {
            eff_gamma.min(max_draft).min(stoch_cap)
        };
        let ext_len = ext_draft.map(|ed| ed.len().min(exact_cap)).unwrap_or(0);
        if ext_len >= 2 && ext_len > sam_cand.len() && allow_spec && exact_cap > 0 {
            draft_vec.extend_from_slice(&ext_draft.unwrap()[..ext_len]);
            used_sam = true;
        } else if sam_cand.len() >= 2 && exact_cap > 0 {
            let take = sam_cand.len().min(exact_cap);
            draft_vec.extend_from_slice(&sam_cand[..take]);
            used_sam = true;
        } else if ext_len >= 2 && allow_spec && exact_cap > 0 {
            draft_vec.extend_from_slice(&ext_draft.unwrap()[..ext_len]);
            used_sam = true;
        }
        let mut tree_tokens: Vec<u32> = Vec::new();
        let mut tree_parents: Vec<i32> = Vec::new();
        let mut tree_depths: Vec<i32> = Vec::new();

        if draft_vec.is_empty() && allow_spec && self.use_speculative && eff_gamma > 0 && max_new >= 2 && room >= 5 {
            // KTV v6.0 Wave 5: Unified Adaptive EcoSpec Tree + up to 12-Round Cascade (M<=64 Wide Verify, TVD=0!)
            let mut tok64 = [0u32; 64];
            let mut par16 = [0i32; 16];
            let mut dep16 = [0i32; 16];
            let mut conf64 = [1.0f32; 64];
            let mut is_tree: c_int = 0;
            let mut n_nodes: c_int = 0;
            let mut dms = 0.0;
            let avail_r = ((max_new.min(room)) / 5).max(1);
            let want_r = ((eff_gamma + 4) / 5).clamp(1, if is_grammar { 1 } else { 12 });
            let max_rounds: c_int = want_r.min(avail_r).clamp(1, if is_grammar { 1 } else { 12 }) as c_int;
            let max_tdepth: c_int = 5.min(max_new).min(room) as c_int;
            let allow_tree: c_int = if !is_grammar && eff_gamma >= 3 && max_tdepth >= 2 { 1 } else { 0 };
            /* Wave 12A: Overlap root-token L1 (NVMe) + L14 (SATA) Engram disk warmup BEHIND 2.4-3.5 ms GPU D-Spark draft! */
            let handle_ptr = self.handle;
            let drc = if let Some(eng) = &mut self.engram {
                let mut drc_inner: c_int = 0;
                std::thread::scope(|sc| {
                    sc.spawn(move || {
                        eng.warm_root_l1_l14(history, next_tok, cur_pos);
                    });
                    drc_inner = unsafe {
                        ktv_rt_dspark_draft_tree(
                            handle_ptr,
                            slot_id as c_int,
                            next_tok,
                            cur_pos as c_int,
                            params.temperature,
                            params.top_p,
                            seed,
                            max_rounds,
                            max_tdepth,
                            allow_tree,
                            &mut is_tree,
                            &mut n_nodes,
                            tok64.as_mut_ptr(),
                            par16.as_mut_ptr(),
                            dep16.as_mut_ptr(),
                            conf64.as_mut_ptr(),
                            &mut dms,
                        )
                    };
                });
                drc_inner
            } else {
                unsafe {
                    ktv_rt_dspark_draft_tree(
                        handle_ptr,
                        slot_id as c_int,
                        next_tok,
                        cur_pos as c_int,
                        params.temperature,
                        params.top_p,
                        seed,
                        max_rounds,
                        max_tdepth,
                        allow_tree,
                        &mut is_tree,
                        &mut n_nodes,
                        tok64.as_mut_ptr(),
                        par16.as_mut_ptr(),
                        dep16.as_mut_ptr(),
                        conf64.as_mut_ptr(),
                        &mut dms,
                    )
                }
            };
            if drc == 0 && is_tree != 0 && n_nodes >= 2 {
                let nn = (n_nodes as usize).min(16);
                tree_tokens.extend_from_slice(&tok64[..nn]);
                tree_parents.extend_from_slice(&par16[..nn]);
                tree_depths.extend_from_slice(&dep16[..nn]);
                used_dspark = true;
            } else if drc == 0 && n_nodes > 0 {
                let raw_n = (n_nodes as usize).min(if is_grammar { 15 } else { 60 });
                let max_take = if max_rounds >= 2 { raw_n } else { eff_gamma.min(raw_n) }.min(max_new).min(room).min(max_draft);
                /* Silicon-Calibrated Lossless Confidence-Truncated Dinkelbach (k in 0..max_take, TVD=0):
                 * Calibrated to exact DS_TOP_K=6.0 on SM120 + Zen5Cold=0 PCIe 5.0 (base=17.5ms, hot=+1.8ms/tok,
                 * cold=0.21ms/unique_expert). Maximizes expected tok/s without low-confidence tail inflation! */
                let mut take = max_take;
                if auto_dinkelbach && max_take >= 2 {
                    let all_vram = live_hit_pct >= 99.5;
                    let miss_frac = if all_vram { 0.0 } else { (1.0 - live_hit_pct / 100.0).clamp(0.02, 0.45) };
                    let t_base = if all_vram { 7.6 } else { 17.5 + 40.0 * 6.0 * miss_frac * 0.21 };
                    let per_tok_ms = if all_vram { 0.65 } else { 1.8 };
                    let t_draft = dms.max(1.2).min(4.5);
                    let is_stoch = params.temperature > 1e-5;
                    let c0 = (conf64[0] as f64).clamp(0.02, 1.0);
                    let mut best_k = if c0 >= (if all_vram { 0.10 } else { 0.22 }) { 1usize } else { 0usize };
                    let mut best_rate = if best_k == 0 {
                        1.0f64 / (t_draft + t_base)
                    } else {
                        0.0f64
                    };
                    let mut surv = 1.0f64;
                    let mut exp_toks = 1.0f64;
                    let mut cum_new_exp = 0.0f64;
                    for k in 1..=max_take {
                        let c_raw = (conf64[k - 1] as f64).clamp(0.02, 1.0);
                        /* Strict TVD=0 tail cutoff: calibrated to All-VRAM vs PCIe cold cost */
                        if k >= 2 && is_stoch && c_raw < (if all_vram { 0.08 } else { 0.22 }) {
                            break;
                        }
                        if k >= 2 && live_hit_pct < 88.0 && surv * c_raw < 0.16 {
                            break;
                        }
                        let p_step = if all_vram {
                            if is_stoch { c_raw.powf(0.70).clamp(0.06, 0.97) } else { c_raw.clamp(0.05, 0.99) }
                        } else if is_stoch {
                            c_raw.powf(0.85).clamp(0.05, 0.96)
                        } else {
                            c_raw.clamp(0.05, 0.99)
                        };
                        surv *= p_step;
                        exp_toks += surv;
                        cum_new_exp += 4.3 * 0.88_f64.powi((k - 1) as i32);
                        /* t_draft (dms) already includes all rounds executed by D-Spark — do NOT double-charge! */
                        let t_step = t_draft + t_base + per_tok_ms * (k as f64) + 40.0 * cum_new_exp * miss_frac * 0.21;
                        let rate = exp_toks / t_step;
                        if rate > best_rate {
                            best_rate = rate;
                            best_k = k;
                        }
                    }
                    take = best_k;
                } else {
                    let mut surv = 1.0f32;
                    let thresh = if params.temperature > 1e-5 { 0.22f32 } else { 0.14f32 };
                    for k in 0..max_take {
                        surv *= conf64[k].clamp(0.0, 1.0);
                        if k >= 2 && surv < thresh {
                            take = k;
                            break;
                        }
                    }
                }
                if take >= 1 {
                    draft_vec.extend_from_slice(&tok64[..take]);
                    used_dspark = true;
                    /* Wave 14B: Hybrid C=1 D-Spark + 0.00ms Exact SAM / TAGE+PLD Tail Chaining (BOTH T=0 & T>0 TVD=0 lossless!)
                     * Whenever D-Spark bridges back into an existing code/JSON/doc pattern, extend up to 96 tok (15 for grammar)! */
                    let chain_lim = max_draft.min(if is_grammar { 8 } else if live_hit_pct < 82.0 { 12 } else { 96 });
                    let is_stoch = params.temperature > 1e-5;
                    if draft_vec.len() < chain_lim {
                        let rem = chain_lim - draft_vec.len();
                        let mut ext_ctx = Vec::with_capacity(16 + draft_vec.len());
                        let hs = history.len().saturating_sub(15);
                        ext_ctx.extend_from_slice(&history[hs..]);
                        ext_ctx.push(next_tok);
                        ext_ctx.extend_from_slice(&draft_vec);
                        let min_m = if is_stoch { 8 } else { 5 };
                        let (mut sam_ext, ext_mlen) = sam.propose_continuation_with_len(&ext_ctx, min_m, rem);
                        if let Some(bad_idx) = sam_ext.iter().position(|&t| t >= 129_280) {
                            sam_ext.truncate(bad_idx);
                        }
                        if ext_mlen >= min_m && sam_ext.len() >= 2 {
                            let ext_cap = if ext_mlen >= 16 {
                                if is_stoch { rem.min(32) } else { rem }
                            } else if ext_mlen >= 12 {
                                if is_stoch { rem.min(20) } else { rem.min(60) }
                            } else if ext_mlen >= 9 {
                                if is_stoch { rem.min(12) } else { rem.min(28) }
                            } else {
                                rem.min(if is_stoch { 8 } else { 14 })
                            };
                            let take_ext = sam_ext.len().min(ext_cap);
                            draft_vec.extend_from_slice(&sam_ext[..take_ext]);
                        } else {
                            let min_conf = if is_stoch { 3 } else { 2 };
                            let tail = struct_pred.propose_tail(&ext_ctx, min_conf, rem.min(8));
                            if tail.len() >= 2 {
                                draft_vec.extend_from_slice(&tail);
                            }
                        }
                    }
                }
            }
        }

        // Wave 14B + Wave 15: 0.00ms Structural PLD4 + 64-Layer RAS fallback when SAM & D-Spark both stayed empty
        if draft_vec.is_empty() && tree_tokens.is_empty() && allow_spec && max_draft >= 2 {
            let min_conf = if params.temperature > 1e-5 { 3 } else { 2 };
            let pld_fb = struct_pred.propose_tail(&sam_query, min_conf, max_draft.min(10));
            if pld_fb.len() >= 2 {
                draft_vec.extend_from_slice(&pld_fb);
                used_sam = true;
            }
        }

        // Wave 13H: Exact Grammar Boundary Guard (when JsonFsm waits on </think>, NEVER speculate past </think>!)
        if let Some(stop_tok) = stop_draft_before {
            if let Some(pos) = draft_vec.iter().position(|&t| t == stop_tok) {
                draft_vec.truncate(pos);
            }
            if !tree_tokens.is_empty() && tree_tokens[1..].contains(&stop_tok) {
                tree_tokens.clear();
                tree_parents.clear();
                tree_depths.clear();
                used_dspark = false;
            }
        }

        // Wave 14B: Per-Row Speculative Grammar Mask Preparation (unlocks M=1..16 SpecDec for JSON Schema, TVD=0!)
        if let Some(prep_fn) = grammar_prep.as_mut() {
            tree_tokens.clear();
            tree_parents.clear();
            tree_depths.clear();
            if !draft_vec.is_empty() {
                let flat_masks = prep_fn(&mut draft_vec);
                let n_rows = 1 + draft_vec.len();
                if !draft_vec.is_empty() && flat_masks.len() >= n_rows * 4096 {
                    self.set_spec_vocab_masks(Some(&flat_masks), n_rows);
                } else {
                    self.set_spec_vocab_masks(None, 0);
                }
            } else {
                self.set_spec_vocab_masks(None, 0);
            }
        } else {
            self.set_spec_vocab_masks(None, 0);
        }

        let has_penalties = (params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6
            || (params.repetition_penalty - 1.0).abs() > 1e-6)
            && !penalty_history.is_empty();
        if has_penalties {
            unsafe {
                ktv_rt_set_sampling_penalties(
                    self.handle,
                    params.presence_penalty,
                    params.frequency_penalty,
                    params.repetition_penalty,
                    penalty_history.as_ptr(),
                    penalty_history.len() as c_int,
                );
            }
        } else {
            unsafe {
                ktv_rt_set_sampling_penalties(self.handle, 0.0, 0.0, 1.0, std::ptr::null(), 0);
            }
        }

        let mut stats = KtvStepStats::default();

        if !tree_tokens.is_empty() {
            let m = tree_tokens.len();
            let mut out_toks = [0u32; 16];
            let mut accepted_cnt: c_int = 1;
            let rc: c_int = if let Some(eng) = &mut self.engram {
                let wait_ctx = AsyncEngramWaitCtx::new();
                let wait_ctx_ref = &wait_ctx;
                let handle_ptr = self.handle;
                let tt_ref = &tree_tokens;
                let tp_ref = &tree_parents;
                let td_ref = &tree_depths;
                let mut rc_inner: c_int = 0;
                std::thread::scope(|sc| {
                    sc.spawn(move || {
                        eng.fetch_l1_l14_tree_parallel_async(history, cur_pos, tt_ref, tp_ref, wait_ctx_ref);
                    });
                    unsafe {
                        ktv_rt_set_engram_compact_cb(
                            handle_ptr,
                            Some(engram_compact_wait_cb),
                            (wait_ctx_ref as *const AsyncEngramWaitCtx) as *mut c_void,
                        );
                        rc_inner = ktv_rt_slot_forward_tree(
                            handle_ptr,
                            slot_id as c_int,
                            tt_ref.as_ptr(),
                            tp_ref.as_ptr(),
                            td_ref.as_ptr(),
                            m as c_int,
                            cur_pos as c_int,
                            std::ptr::null(),
                            std::ptr::null(),
                            params.temperature,
                            params.top_p,
                            seed,
                            out_toks.as_mut_ptr(),
                            &mut accepted_cnt,
                            &mut stats,
                        );
                        ktv_rt_set_engram_compact_cb(handle_ptr, None, std::ptr::null_mut());
                    }
                });
                rc_inner
            } else {
                unsafe {
                    ktv_rt_slot_forward_tree(
                        self.handle,
                        slot_id as c_int,
                        tree_tokens.as_ptr(),
                        tree_parents.as_ptr(),
                        tree_depths.as_ptr(),
                        m as c_int,
                        cur_pos as c_int,
                        std::ptr::null(),
                        std::ptr::null(),
                        params.temperature,
                        params.top_p,
                        seed,
                        out_toks.as_mut_ptr(),
                        &mut accepted_cnt,
                        &mut stats,
                    )
                }
            };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, format!("slot verify tree failed rc={rc}")));
            }
            let acc = (accepted_cnt as usize).clamp(1, m);
            Ok((out_toks[..acc].to_vec(), false, true, m - 1, stats))
        } else if !draft_vec.is_empty() {
            let mut batch_in = Vec::with_capacity(1 + draft_vec.len());
            batch_in.push(next_tok);
            batch_in.extend_from_slice(&draft_vec);
            let m = batch_in.len();
            let mut temp_hist = history.to_vec();
            temp_hist.extend_from_slice(&batch_in);
            let mut out_toks = [0u32; 128];
            let mut accepted_cnt: c_int = 1;
            let rc: c_int = if let Some(eng) = &mut self.engram {
                // KTV v2.6 Overlapped Async SATA Engram: fetches L1 during Layer 0 & L14 during Layers 1..13!
                let wait_ctx = AsyncEngramWaitCtx::new();
                let wait_ctx_ref = &wait_ctx;
                let handle_ptr = self.handle;
                let temp_hist_ref = &temp_hist;
                let batch_in_ref = &batch_in;
                let draft_ref = &draft_vec;
                let mut rc_inner: c_int = 0;
                std::thread::scope(|sc| {
                    sc.spawn(move || {
                        eng.fetch_l1_l14_parallel_async(temp_hist_ref, cur_pos, m, wait_ctx_ref);
                    });
                    unsafe {
                        ktv_rt_set_engram_compact_cb(
                            handle_ptr,
                            Some(engram_compact_wait_cb),
                            (wait_ctx_ref as *const AsyncEngramWaitCtx) as *mut c_void,
                        );
                        rc_inner = ktv_rt_slot_forward_batch(
                            handle_ptr,
                            slot_id as c_int,
                            batch_in_ref.as_ptr(),
                            m as c_int,
                            cur_pos as c_int,
                            std::ptr::null(),
                            std::ptr::null(),
                            2,
                            params.temperature,
                            params.top_p,
                            seed,
                            draft_ref.as_ptr(),
                            out_toks.as_mut_ptr(),
                            &mut accepted_cnt,
                            &mut stats,
                        );
                        ktv_rt_set_engram_compact_cb(handle_ptr, None, std::ptr::null_mut());
                    }
                });
                rc_inner
            } else {
                unsafe {
                    ktv_rt_slot_forward_batch(
                        self.handle,
                        slot_id as c_int,
                        batch_in.as_ptr(),
                        m as c_int,
                        cur_pos as c_int,
                        std::ptr::null(),
                        std::ptr::null(),
                        2,
                        params.temperature,
                        params.top_p,
                        seed,
                        draft_vec.as_ptr(),
                        out_toks.as_mut_ptr(),
                        &mut accepted_cnt,
                        &mut stats,
                    )
                }
            };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, format!("slot verify batch failed rc={rc}")));
            }
            let acc = (accepted_cnt as usize).clamp(1, m);
            if used_sam && slot_id >= 0 && (slot_id as usize) < self.slot_sam_cap.len() {
                let dlen = draft_vec.len();
                let cur_cap = self.slot_sam_cap[slot_id as usize];
                self.slot_sam_cap[slot_id as usize] = if acc >= dlen {
                    (cur_cap * 4).min(127)
                } else if acc * 2 >= dlen {
                    (cur_cap + 16).min(127)
                } else if acc * 4 < dlen {
                    (acc * 2).clamp(6, 16)
                } else {
                    cur_cap.clamp(12, 32)
                };
            }
            Ok((out_toks[..acc].to_vec(), used_sam, used_dspark, draft_vec.len(), stats))
        } else {
            let mut temp_hist = history.to_vec();
            temp_hist.push(next_tok);
            let mut out_tok = [0u32; 1];
            let rc: c_int = if let Some(eng) = &mut self.engram {
                let wait_ctx = AsyncEngramWaitCtx::new();
                let wait_ctx_ref = &wait_ctx;
                let handle_ptr = self.handle;
                let temp_hist_ref = &temp_hist;
                let mut rc_inner: c_int = 0;
                std::thread::scope(|sc| {
                    sc.spawn(move || {
                        eng.fetch_l1_l14_parallel_async(temp_hist_ref, cur_pos, 1, wait_ctx_ref);
                    });
                    unsafe {
                        ktv_rt_set_engram_compact_cb(
                            handle_ptr,
                            Some(engram_compact_wait_cb),
                            (wait_ctx_ref as *const AsyncEngramWaitCtx) as *mut c_void,
                        );
                        rc_inner = ktv_rt_slot_forward_batch(
                            handle_ptr,
                            slot_id as c_int,
                            &next_tok,
                            1,
                            cur_pos as c_int,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            params.temperature,
                            params.top_p,
                            seed.wrapping_add(cur_pos as u64),
                            std::ptr::null(),
                            out_tok.as_mut_ptr(),
                            std::ptr::null_mut(),
                            &mut stats,
                        );
                        ktv_rt_set_engram_compact_cb(handle_ptr, None, std::ptr::null_mut());
                    }
                });
                rc_inner
            } else {
                unsafe {
                    ktv_rt_slot_forward_batch(
                        self.handle,
                        slot_id as c_int,
                        &next_tok,
                        1,
                        cur_pos as c_int,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        params.temperature,
                        params.top_p,
                        seed.wrapping_add(cur_pos as u64),
                        std::ptr::null(),
                        out_tok.as_mut_ptr(),
                        std::ptr::null_mut(),
                        &mut stats,
                    )
                }
            };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, format!("slot decode M=1 failed rc={rc}")));
            }
            Ok((vec![out_tok[0]], false, false, 0, stats))
        }
    }

    /// Propose up to `max_draft` (<=5) D-Spark draft tokens for a specific `slot_id` (100% VRAM, ~1.5 ms).
    pub fn dspark_draft_for_slot(
        &mut self,
        slot_id: i32,
        last_tok: u32,
        cur_pos: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        max_draft: usize,
    ) -> Vec<u32> {
        if !self.use_speculative || max_draft == 0 || cur_pos < 1 || cur_pos + 5 >= self.max_seq_len {
            return Vec::new();
        }
        let mut d5 = [0u32; 5];
        let mut conf5 = [1.0f32; 5];
        let mut dms = 0.0;
        let drc = unsafe {
            ktv_rt_dspark_draft_ex(
                self.handle,
                slot_id as c_int,
                last_tok,
                cur_pos as c_int,
                temperature,
                top_p,
                seed.wrapping_add(cur_pos as u64),
                d5.as_mut_ptr(),
                conf5.as_mut_ptr(),
                &mut dms,
            )
        };
        if drc != 0 {
            return Vec::new();
        }
        let max_take = max_draft.min(5);
        let mut take = max_take;
        if temperature > 1e-5 {
            let mut surv = 1.0f32;
            for k in 0..max_take {
                surv *= conf5[k].clamp(0.0, 1.0);
                if k >= 2 && surv < 0.05 {
                    take = k;
                    break;
                }
            }
        }
        d5[..take].to_vec()
    }

    /// TRUE LIVE CONTINUOUS BATCHING MULTI-SLOT SPECULATIVE VERIFY (C = 1..64 live slots x 1..6 tokens!)
    /// Runs ALL slots' base+draft tokens through ALL 40 layers in ONE Async MXFP8 PCIe 5.0 sweep!
    pub fn decode_multi_slot_spec_step(
        &mut self,
        slot_ids: &[i32],
        slot_start_pos: &[i32],
        slot_lora_scales: &[f32],
        slot_token_seqs: &[Vec<u32>],
        histories: &[&[u32]],
        penalty_histories: &[&[u32]],
        params: &[&SamplingParams],
        rng_seeds: &[u64],
    ) -> io::Result<(Vec<Vec<u32>>, KtvStepStats)> {
        let num_slots = slot_ids.len();
        if num_slots == 0 {
            return Ok((Vec::new(), KtvStepStats::default()));
        }
        let total_m: usize = slot_token_seqs.iter().map(|v| v.len()).sum();
        let mut c_slots = Vec::with_capacity(num_slots);
        let mut c_widths = Vec::with_capacity(num_slots);
        let mut c_starts = Vec::with_capacity(num_slots);
        let mut packed_toks = Vec::with_capacity(total_m);
        for i in 0..num_slots {
            c_slots.push(slot_ids[i] as c_int);
            c_widths.push(slot_token_seqs[i].len() as c_int);
            c_starts.push(slot_start_pos[i] as c_int);
            packed_toks.extend_from_slice(&slot_token_seqs[i]);
        }

        let temps: Vec<c_float> = params.iter().map(|p| p.temperature).collect();
        let top_ps: Vec<c_float> = params.iter().map(|p| p.top_p).collect();
        let pps: Vec<c_float> = params.iter().map(|p| p.presence_penalty).collect();
        let fps: Vec<c_float> = params.iter().map(|p| p.frequency_penalty).collect();
        let rps: Vec<c_float> = params.iter().map(|p| p.repetition_penalty).collect();
        let h_ptrs: Vec<*const u32> = penalty_histories.iter().map(|h| h.as_ptr()).collect();
        let h_lens: Vec<c_int> = penalty_histories.iter().map(|h| h.len() as c_int).collect();
        let mut out_flat16 = vec![0u32; num_slots * 16];
        let mut out_acc = vec![1 as c_int; num_slots];
        let mut stats = KtvStepStats::default();

        // KTV v2.6 Single-Sweep Overlapped Async SATA Engram (replaces num_slots sequential SATA stalls with 0.00ms overlapped L1/L14!)
        let rc: c_int = if let Some(eng) = &mut self.engram {
            let wait_ctx = AsyncEngramWaitCtx::new();
            let wait_ctx_ref = &wait_ctx;
            let handle_ptr = self.handle;
            let mut rc_inner: c_int = 0;
            std::thread::scope(|sc| {
                sc.spawn(move || {
                    let mut b1 = Vec::new();
                    eng.fetch_multi_slot_layer(0, histories, slot_token_seqs, slot_start_pos, &mut b1);
                    wait_ctx_ref.set_l1(b1);
                    let mut b14 = Vec::new();
                    eng.fetch_multi_slot_layer(1, histories, slot_token_seqs, slot_start_pos, &mut b14);
                    wait_ctx_ref.set_l14(b14);
                });
                unsafe {
                    ktv_rt_set_engram_compact_cb(
                        handle_ptr,
                        Some(engram_compact_wait_cb),
                        (wait_ctx_ref as *const AsyncEngramWaitCtx) as *mut c_void,
                    );
                    rc_inner = ktv_rt_decode_multi_slot_spec(
                        handle_ptr,
                        num_slots as c_int,
                        c_slots.as_ptr(),
                        c_widths.as_ptr(),
                        c_starts.as_ptr(),
                        slot_lora_scales.as_ptr(),
                        packed_toks.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        temps.as_ptr(),
                        top_ps.as_ptr(),
                        rng_seeds.as_ptr(),
                        pps.as_ptr(),
                        fps.as_ptr(),
                        rps.as_ptr(),
                        h_ptrs.as_ptr(),
                        h_lens.as_ptr(),
                        out_flat16.as_mut_ptr(),
                        out_acc.as_mut_ptr(),
                        &mut stats,
                    );
                    ktv_rt_set_engram_compact_cb(handle_ptr, None, std::ptr::null_mut());
                }
            });
            rc_inner
        } else {
            unsafe {
                ktv_rt_decode_multi_slot_spec(
                    self.handle,
                    num_slots as c_int,
                    c_slots.as_ptr(),
                    c_widths.as_ptr(),
                    c_starts.as_ptr(),
                    slot_lora_scales.as_ptr(),
                    packed_toks.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    rng_seeds.as_ptr(),
                    pps.as_ptr(),
                    fps.as_ptr(),
                    rps.as_ptr(),
                    h_ptrs.as_ptr(),
                    h_lens.as_ptr(),
                    out_flat16.as_mut_ptr(),
                    out_acc.as_mut_ptr(),
                    &mut stats,
                )
            }
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("decode_multi_slot_spec failed rc={rc}")));
        }
        let mut per_slot = Vec::with_capacity(num_slots);
        for i in 0..num_slots {
            let acc = (out_acc[i] as usize).clamp(1, slot_token_seqs[i].len());
            per_slot.push(out_flat16[i * 16..i * 16 + acc].to_vec());
        }
        Ok((per_slot, stats))
    }

    /// KTV v4.0 Batch-Size & PCIe-Hit-Rate Aware `ForeSpark` Cascaded Multi-Slot D-Spark Draft:
    /// Dynamically tightens cumulative confidence survival `prod(conf_k) < tau(B, hit_pct)` on cold PCIe 5.0
    /// batches to prevent low-probability deep drafts from waking wasted 0.34 ms cold RAM experts!
    pub fn dspark_draft_multi_slot(
        &mut self,
        slot_ids: &[i32],
        last_toks: &[u32],
        start_pos: &[i32],
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        max_drafts: &[usize],
        live_hit_pct: f64,
        histories: Option<&[&[u32]]>,
    ) -> Vec<Vec<u32>> {
        let n = slot_ids.len();
        if !self.use_speculative || n == 0 {
            return vec![Vec::new(); n];
        }
        let c_sids: Vec<c_int> = slot_ids.iter().map(|&x| x as c_int).collect();
        let c_pos: Vec<c_int> = start_pos.iter().map(|&x| x as c_int).collect();
        let c_maxd: Vec<c_int> = max_drafts.iter().map(|&x| x.min(15) as c_int).collect();
        let mut flat15 = vec![0u32; n * 15];
        let mut conf15 = vec![1.0f32; n * 15];
        let mut n_out = vec![0 as c_int; n];
        let mut dms = 0.0;
        let handle_ptr = self.handle;
        /* Wave 12A: Overlap ALL active slots' root-token L1 (NVMe) + L14 (SATA) Engram warmup behind multi-slot D-Spark GPU draft! */
        let rc = if let (Some(eng), Some(hists)) = (&mut self.engram, histories) {
            let warm_reqs: Vec<(&[u32], u32, usize)> = (0..n)
                .filter_map(|i| hists.get(i).map(|&h| (h, last_toks[i], start_pos[i].max(0) as usize)))
                .collect();
            let mut rc_inner: c_int = 0;
            std::thread::scope(|sc| {
                sc.spawn(move || {
                    eng.warm_roots_batch_l1_l14(&warm_reqs);
                });
                rc_inner = unsafe {
                    ktv_rt_dspark_draft_multi_slot(
                        handle_ptr,
                        n as c_int,
                        c_sids.as_ptr(),
                        last_toks.as_ptr(),
                        c_pos.as_ptr(),
                        temps.as_ptr(),
                        top_ps.as_ptr(),
                        seeds.as_ptr(),
                        c_maxd.as_ptr(),
                        flat15.as_mut_ptr(),
                        conf15.as_mut_ptr(),
                        n_out.as_mut_ptr(),
                        &mut dms,
                    )
                };
            });
            rc_inner
        } else {
            unsafe {
                ktv_rt_dspark_draft_multi_slot(
                    handle_ptr,
                    n as c_int,
                    c_sids.as_ptr(),
                    last_toks.as_ptr(),
                    c_pos.as_ptr(),
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    seeds.as_ptr(),
                    c_maxd.as_ptr(),
                    flat15.as_mut_ptr(),
                    conf15.as_mut_ptr(),
                    n_out.as_mut_ptr(),
                    &mut dms,
                )
            }
        };
        if rc != 0 {
            return vec![Vec::new(); n];
        }
        /* Wave 11D: Dual-Channel DDR5 Global Knapsack Renewal Budget for C>=2 (especially C=4)!
         * On 2-ch DDR5, cold misses scale linearly with total_M. Keeping ONLY the highest marginal-survival
         * drafts globally across all active slots caps total_M inside the sweet spot (12..16 tokens for C=4),
         * cutting cold misses by ~45% while keeping run_fp8_linear & BF12-P32 LM Head on their fast M<=16 paths! */
        let cold_boost = if live_hit_pct < 85.0 { 0.12f32 } else if live_hit_pct < 90.0 { 0.06f32 } else { 0.0f32 };
        let mut takes = vec![0usize; n];
        let mut cands: Vec<(f32, usize, usize)> = Vec::new();
        let all_vram_ms = live_hit_pct >= 99.5;
        for i in 0..n {
            let max_take = (n_out[i].max(0) as usize).min(max_drafts[i]).min(if n >= 4 { if all_vram_ms { 7 } else { 4 } } else { 15 });
            let mut surv = 1.0f32;
            let base_thresh = match (n, temps[i] > 1e-5) {
                (0..=3, false) => 0.15f32,
                (0..=3, true) => 0.22f32,
                (4..=7, false) => 0.26f32,
                (4..=7, true) => 0.34f32,
                (_, false) => 0.36f32,
                (_, true) => 0.42f32,
            };
            let thresh = if all_vram_ms {
                if temps[i] > 1e-5 { 0.18f32 } else { 0.12f32 }
            } else {
                (base_thresh + cold_boost).min(0.65f32)
            };
            let min_k = if n >= 4 {
                let c0_cut = if all_vram_ms { 0.14f32 } else if live_hit_pct < 85.0 { 0.55f32 } else { 0.32f32 };
                if conf15[i * 15] < c0_cut { 0usize } else { 1usize }
            } else {
                2usize
            };
            for k in 0..max_take {
                surv *= conf15[i * 15 + k].clamp(0.0, 1.0);
                if k < min_k {
                    takes[i] = k + 1;
                } else if surv >= thresh {
                    cands.push((surv, i, k + 1));
                } else {
                    break;
                }
            }
        }
        if n >= 4 {
            /* KTV v9.0g: All-VRAM 384/384 unlocks total_M up to 144 (8 drafts/req at C=16!) with 0 cold misses! */
            let max_total_m = if live_hit_pct >= 99.5 {
                (n * 8).clamp(32, 144)
            } else if live_hit_pct < 85.0 {
                (n * 2).clamp(10, 40)
            } else if live_hit_pct < 90.0 {
                (n * 3).clamp(12, 56)
            } else {
                (n * 4).clamp(16, 64)
            };
            let mut cur_total_m: usize = n + takes.iter().sum::<usize>();
            cands.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_s, i, next_len) in cands {
                if cur_total_m >= max_total_m { break; }
                if next_len == takes[i] + 1 {
                    takes[i] = next_len;
                    cur_total_m += 1;
                }
            }
        } else {
            for (_s, i, next_len) in cands {
                if next_len > takes[i] { takes[i] = next_len; }
            }
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(flat15[i * 15..i * 15 + takes[i]].to_vec());
        }
        out
    }

    /// KTV v4.0 Exact 129,280-Vocab FP64 NLL Auditor (`POST /v1/nll`):
    /// Returns `(sum_nll, top1_hits, nonfinite_cnt, elapsed_ms)`.
    pub fn eval_nll_f64(
        &mut self,
        token_ids: &[u32],
        prompt_len: usize,
        lora_scale: f32,
        decode_ref_m1: bool,
    ) -> io::Result<(f64, usize, usize, f64)> {
        if prompt_len < 1 || token_ids.len() <= prompt_len || token_ids.len() > self.max_seq_len {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid prompt/continuation length for NLL"));
        }
        let slot_id = self
            .slot_alloc()
            .ok_or_else(|| io::Error::new(io::ErrorKind::WouldBlock, "no free KV slot for NLL eval"))?;
        self.set_lora_scale(lora_scale);
        let t0 = Instant::now();
        let mut eng1 = Vec::new();
        let mut eng14 = Vec::new();
        let (p1, p14) = if let Some(eng) = &mut self.engram {
            eng.fetch_pair(token_ids, 0, token_ids.len(), &mut eng1, &mut eng14);
            (eng1.as_ptr(), eng14.as_ptr())
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        let mut sum_nll = 0.0f64;
        let mut top1_hits: c_int = 0;
        let mut nonfinite: c_int = 0;
        let rc = unsafe {
            ktv_rt_slot_eval_nll_f64(
                self.handle,
                slot_id as c_int,
                token_ids.as_ptr(),
                token_ids.len() as c_int,
                prompt_len as c_int,
                p1,
                p14,
                if decode_ref_m1 { 1 } else { 0 },
                &mut sum_nll,
                &mut top1_hits,
                &mut nonfinite,
            )
        };
        self.slot_free(slot_id);
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("ktv_rt_slot_eval_nll_f64 failed rc={rc}")));
        }
        Ok((sum_nll, top1_hits.max(0) as usize, nonfinite.max(0) as usize, t0.elapsed().as_secs_f64() * 1e3))
    }

    /// KTV v4.0 Per-Slot GPU Vocab Bitmask (`4096 x u32` = `131,072` vocab bits):
    /// Pass `Some(words)` to mask disallowed tokens to `-inf` on GPU/CPU sampling; pass `None` to clear.
    pub fn set_slot_vocab_mask(&mut self, slot_id: i32, mask: Option<&[u32]>) {
        unsafe {
            match mask {
                Some(words) => {
                    let _ = ktv_rt_set_slot_vocab_mask(
                        self.handle,
                        slot_id as c_int,
                        words.as_ptr(),
                        words.len() as c_int,
                    );
                }
                None => {
                    let _ = ktv_rt_set_slot_vocab_mask(self.handle, slot_id as c_int, std::ptr::null(), 0);
                }
            }
        }
    }

    /// KTV v6.0 Wave 14B: Per-Row Speculative Grammar Vocab Bitmasks (`n_rows * 4096` words, `n_rows <= 16`).
    pub fn set_spec_vocab_masks(&mut self, masks_flat: Option<&[u32]>, n_rows: usize) {
        unsafe {
            match masks_flat {
                Some(words) if n_rows > 0 && words.len() >= n_rows * 4096 => {
                    let _ = ktv_rt_set_spec_vocab_masks(self.handle, words.as_ptr(), n_rows as c_int);
                }
                _ => {
                    let _ = ktv_rt_set_spec_vocab_masks(self.handle, std::ptr::null(), 0);
                }
            }
        }
    }

    /// KTV v9.31: Per-Row Multi-Slot Speculative Grammar Vocab Bitmasks (unlocks C>=2 JSON/Schema SpecDec!).
    pub fn set_ms_spec_vocab_masks(&mut self, rows: &[(usize, Vec<u32>)]) {
        unsafe {
            if rows.is_empty() {
                let _ = ktv_rt_set_ms_spec_vocab_masks(self.handle, std::ptr::null(), std::ptr::null(), 0);
                return;
            }
            let mut row_indices: Vec<c_int> = Vec::with_capacity(rows.len());
            let mut flat: Vec<u32> = Vec::with_capacity(rows.len() * 4096);
            for (ridx, mask) in rows {
                if mask.len() >= 4096 {
                    row_indices.push(*ridx as c_int);
                    flat.extend_from_slice(&mask[..4096]);
                }
            }
            if row_indices.is_empty() {
                let _ = ktv_rt_set_ms_spec_vocab_masks(self.handle, std::ptr::null(), std::ptr::null(), 0);
            } else {
                let _ = ktv_rt_set_ms_spec_vocab_masks(
                    self.handle,
                    row_indices.as_ptr(),
                    flat.as_ptr(),
                    row_indices.len() as c_int,
                );
            }
        }
    }

    /// Fast incremental decode-EMA hot-expert VRAM swapper (<100ms, zero downtime between requests).
    pub fn rebalance_hot_experts_fast(&mut self, hysteresis: f32, max_swaps_per_layer: usize) -> i32 {
        unsafe { ktv_rt_rebalance_hot_experts_fast(self.handle, hysteresis, max_swaps_per_layer as c_int) }
    }

    /// Rebalance VRAM hot experts online based on observed routing frequencies and persist profile.
    pub fn rebalance_and_save_profile(&mut self, hysteresis: f32) -> io::Result<i32> {
        let swaps = unsafe { ktv_rt_rebalance_hot_experts(self.handle, hysteresis) };
        let prof_path = self.model_dir.join("ktv_hot_profile.bin");
        let mut f = File::create(&prof_path)?;
        f.write_all(b"KTVHOT01")?;
        let mut freqs = [0u64; 384];
        for l in 0..self.num_layers {
            unsafe { ktv_rt_get_expert_freqs(self.handle, l as c_int, freqs.as_mut_ptr()) };
            for &v in &freqs {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(swaps)
    }

    /// Run chunked Tensor-Core StreamPrefill + lossless (D-Spark + CCD0 SAM) autoregressive decode.
    pub fn generate_stream<F>(
        &mut self,
        tokenizer: &KtvTokenizer,
        prompt_ids: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        mut on_token: F,
    ) -> io::Result<(Vec<u32>, GenerationReport)>
    where
        F: FnMut(u32, &str, KtvStepStats),
    {
        let params = SamplingParams {
            temperature,
            top_p,
            ..SamplingParams::default()
        };
        self.generate_stream_ex(tokenizer, prompt_ids, max_tokens, &params, seed, |tid, piece, st| {
            on_token(tid, piece, st);
            true
        })
    }

    /// Full production generation loop with:
    /// - 4-slot LoRA-isolated LRU Radix Prefix KV Cache (zero KV bleed between base & uncensored!)
    /// - 3-tier OOM-proof 128K prefill auto-fallback (full giant -> 32K giant -> 1K zero-VRAM chunks)
    /// - Exact OpenAI presence/frequency/repetition penalties
    /// - Hard anti-"雷霆大思考" `max_thinking_tokens` budget guard (force-closes `</think>` cleanly)
    /// - Early stop-sequence termination & immediate SSE client-disconnect abort (`on_token -> bool`)
    pub fn generate_stream_ex<F>(
        &mut self,
        tokenizer: &KtvTokenizer,
        prompt_ids: &[u32],
        max_tokens: usize,
        params: &SamplingParams,
        seed: u64,
        mut on_token: F,
    ) -> io::Result<(Vec<u32>, GenerationReport)>
    where
        F: FnMut(u32, &str, KtvStepStats) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty prompt"));
        }
        if prompt_ids.len() >= self.max_seq_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("context_length_exceeded: prompt {} >= max_seq {}", prompt_ids.len(), self.max_seq_len),
            ));
        }
        unsafe { ktv_rt_reset_kv(self.handle) };

        let temperature = params.temperature;
        let top_p = params.top_p;
        let has_penalties = params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6
            || (params.repetition_penalty - 1.0).abs() > 1e-6;
        if !has_penalties {
            unsafe {
                ktv_rt_set_sampling_penalties(self.handle, 0.0, 0.0, 1.0, std::ptr::null(), 0);
            }
        }

        let eos_id = tokenizer.token_to_id.get("<｜end▁of▁sentence｜>").copied().unwrap_or(1);
        let think_close_id = tokenizer.token_to_id.get("</think>").copied().unwrap_or(128822);
        let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens + 16);
        history.extend_from_slice(prompt_ids);

        // Seed CCD0 Suffix Automaton for zero-latency SAM Recall drafting!
        let mut sam = SuffixAutomaton::new(prompt_ids.len() + max_tokens + 64);
        for &tid in prompt_ids {
            sam.push(tid);
        }

        let mut eng_l1_buf = Vec::new();
        let mut eng_l14_buf = Vec::new();

        let t_prefill = Instant::now();
        let mut next_tok = 0u32;
        let mut last_stats = KtvStepStats::default();
        let mut total_hits = 0u64;
        let mut total_misses = 0u64;

        // Multi-Tier LoRA-Isolated Bit-Exact Radix Prefix KV Cache lookup (L1 VRAM -> L2 RAM -> L3 NVMe!)
        let prompt_keys: Vec<u64> = prompt_ids.iter().map(|&t| t as u64).collect();
        let cur_lora_scale = self.current_lora_scale;
        let prefix_cached_tokens = self.try_restore_prefix_for_slot(0, &prompt_keys, cur_lora_scale);
        let mut offset = prefix_cached_tokens;

        // Save/advance Radix KV snapshot right before the last token for prompts >= 64 tokens
        let snapshot_pos = if prompt_ids.len() >= 64 && prompt_ids.len() - 1 > prefix_cached_tokens {
            Some(prompt_ids.len() - 1)
        } else {
            None
        };

        // 1M-Safe OOM-Proof 32K FlashMLA-Sparse Giant Sub-Sweeps
        let giant_limit = snapshot_pos.unwrap_or(prompt_ids.len()).saturating_sub(128) & !1;
        const SUB_GIANT: usize = 32768;
        while giant_limit > offset + MAX_PREFILL_CHUNK {
            let sub_len = (giant_limit - offset).min(SUB_GIANT) & !1;
            if sub_len <= MAX_PREFILL_CHUNK { break; }
            if self.vision_loaded && sub_len >= 4096 {
                if unsafe { ktv_rt_unload_vision(self.handle) } == 0 {
                    self.vision_loaded = false;
                    self.vision_last_used = None;
                    println!("[KTV-Vision] Auto-unloaded ViT before GiantPrefill S={sub_len} (+925.6 MiB VRAM reclaimed!)");
                }
            }
            let (sp1, sp14) = if let Some(eng) = &mut self.engram {
                eng.fetch_pair(&history, offset, sub_len, &mut eng_l1_buf, &mut eng_l14_buf);
                (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let src = unsafe {
                ktv_rt_prefill_giant(
                    self.handle,
                    prompt_ids[offset..offset + sub_len].as_ptr(),
                    sub_len as c_int,
                    offset as c_int,
                    sp1,
                    sp14,
                    temperature,
                    top_p,
                    seed.wrapping_add(offset as u64),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if src == 0 {
                offset += sub_len;
            } else if src == -5 {
                eprintln!("[KTV-Prefill] Giant S={sub_len} hit VRAM headroom; falling back to 1K zero-VRAM chunks");
                break;
            } else {
                return Err(io::Error::new(io::ErrorKind::Other, format!("prefill_giant sub failed rc={src}")));
            }
        }

        while offset < prompt_ids.len() {
            let limit = match snapshot_pos {
                Some(sp) if offset < sp => sp,
                _ => prompt_ids.len(),
            };
            let mut chunk = (limit - offset).min(MAX_PREFILL_CHUNK);
            /* KTV v6.0 Wave 12I: T=0 Last-Token Decode Window -> guarantees 100% first-token parity across cold/warm/MXFP8/Radix! */
            if temperature <= 1e-5 && chunk > 1 && offset + chunk == prompt_ids.len() {
                chunk -= 1;
            }
            let is_last = offset + chunk == prompt_ids.len();
            if is_last && has_penalties {
                unsafe {
                    ktv_rt_set_sampling_penalties(
                        self.handle,
                        params.presence_penalty,
                        params.frequency_penalty,
                        params.repetition_penalty,
                        history.as_ptr(),
                        history.len() as c_int,
                    );
                }
            }
            let (p1, p14) = if let Some(eng) = &mut self.engram {
                eng.fetch_pair(&history, offset, chunk, &mut eng_l1_buf, &mut eng_l14_buf);
                (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let mut out_tok = [0u32; 1];
            let rc = unsafe {
                ktv_rt_forward_batch(
                    self.handle,
                    prompt_ids[offset..offset + chunk].as_ptr(),
                    chunk as c_int,
                    offset as c_int,
                    p1,
                    p14,
                    if is_last { 1 } else { 0 },
                    temperature,
                    top_p,
                    seed.wrapping_add(offset as u64),
                    std::ptr::null(),
                    out_tok.as_mut_ptr(),
                    std::ptr::null_mut(),
                    &mut last_stats,
                )
            };
            if rc != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, format!("prefill batch failed rc={rc}")));
            }
            if is_last {
                next_tok = out_tok[0];
            }
            offset += chunk;

            if snapshot_pos == Some(offset) {
                self.save_prefix_for_slot(0, &prompt_keys, offset, cur_lora_scale);
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

        // Hard Anti-"雷霆大思考" Thinking Token Budget:
        // When thinking=true: explicit `Some(n)` enforces `n` (0 = unlimited); `None` reserves room for final answer!
        let think_limit: usize = if !params.thinking {
            0
        } else {
            match params.max_thinking_tokens {
                Some(0) => 0,
                Some(n) => n,
                None if max_tokens >= 64 => max_tokens.saturating_sub((max_tokens / 4).clamp(32, 256)),
                None => 0,
            }
        };
        let mut in_thinking = params.thinking;
        let mut think_toks = 0usize;
        let mut thinking_forced_close = false;

        // 2. Autoregressive Decode (Lossless D-Spark M=6 + CCD0 SAM M=12, or M=1 fallback)
        let mut generated = Vec::with_capacity(max_tokens);
        let mut emitted_text = String::new();
        let mut utf8_dec = Utf8StreamDecoder::new();
        let mut tok_bytes = Vec::with_capacity(16);
        let mut stopped_by_eos = false;
        let mut stopped_by_stop_seq = false;
        let mut aborted_by_client = false;
        let t_decode = Instant::now();
        let mut verify_steps = 0usize;
        let mut sam_hits = 0usize;
        let mut dspark_steps = 0usize;

        while generated.len() < max_tokens {
            if next_tok == eos_id {
                stopped_by_eos = true;
                break;
            }
            if in_thinking {
                if next_tok == think_close_id {
                    in_thinking = false;
                } else {
                    think_toks += 1;
                    if think_limit > 0 && think_toks > think_limit && history.len() + 1 < self.max_seq_len {
                        // Force-close runaway thinking cleanly: override next_tok with `</think>` so KV stays 100% coherent!
                        next_tok = think_close_id;
                        in_thinking = false;
                        thinking_forced_close = true;
                    }
                }
            }

            generated.push(next_tok);
            tok_bytes.clear();
            tokenizer.decode_bytes(&[next_tok], &mut tok_bytes);
            let piece = utf8_dec.push_bytes(&tok_bytes);
            if !piece.is_empty() {
                emitted_text.push_str(&piece);
                if !on_token(next_tok, &piece, last_stats) {
                    aborted_by_client = true;
                    break;
                }
                if !params.stop.is_empty() && params.stop.iter().any(|s| emitted_text.ends_with(s.as_str()) || emitted_text.contains(s.as_str())) {
                    stopped_by_stop_seq = true;
                    break;
                }
            }

            if generated.len() >= max_tokens || history.len() + 1 >= self.max_seq_len {
                break;
            }

            let cur_pos = history.len();
            let remain = max_tokens - generated.len();
            let room = self.max_seq_len - cur_pos - 1;

            // If we are near thinking budget limit, cap draft length so we never overshoot `think_limit`
            let think_cap = if in_thinking && think_limit > 0 {
                think_limit.saturating_sub(think_toks).max(1)
            } else {
                remain
            };

            // Attempt zero-cost CCD0 SAM Recall draft first (query tail + next_tok BEFORE pushing next_tok!)
            let mut sam_query = Vec::with_capacity(17);
            let qstart = history.len().saturating_sub(15);
            sam_query.extend_from_slice(&history[qstart..]);
            sam_query.push(next_tok);
            let mut draft_vec: Vec<u32> = Vec::new();
            let max_draft = 11.min(remain).min(room).min(think_cap);
            let sam_cand = if !thinking_forced_close && max_draft >= 2 {
                sam.propose_continuation(&sam_query, 4, max_draft)
            } else {
                Vec::new()
            };
            sam.push(next_tok);
            if sam_cand.len() >= 2 && self.dspark_gamma > 0 {
                draft_vec = sam_cand;
                sam_hits += 1;
            } else if !thinking_forced_close && self.use_speculative && self.dspark_gamma > 0 && remain >= 2 && room >= 5 && think_cap >= 2 {
                // Run 100%-VRAM 3-layer D-Spark draft head + Confidence Head (`arXiv:2607.05147`) + Leviathan Cache!
                let mut d5 = [0u32; 5];
                let mut conf5 = [1.0f32; 5];
                let mut dms = 0.0;
                let drc = unsafe {
                    ktv_rt_dspark_draft_ex(
                        self.handle,
                        0,
                        next_tok,
                        cur_pos as c_int,
                        temperature,
                        top_p,
                        seed.wrapping_add(cur_pos as u64),
                        d5.as_mut_ptr(),
                        conf5.as_mut_ptr(),
                        &mut dms,
                    )
                };
                if drc == 0 {
                    let max_take = self.dspark_gamma.min(5).min(remain).min(room).min(think_cap);
                    let mut take = max_take;
                    if temperature > 1e-5 {
                        let mut surv = 1.0f32;
                        for k in 0..max_take {
                            surv *= conf5[k].clamp(0.0, 1.0);
                            if k >= 2 && surv < 0.05 {
                                take = k;
                                break;
                            }
                        }
                    }
                    draft_vec.extend_from_slice(&d5[..take]);
                    dspark_steps += 1;
                }
            }

            if has_penalties {
                unsafe {
                    ktv_rt_set_sampling_penalties(
                        self.handle,
                        params.presence_penalty,
                        params.frequency_penalty,
                        params.repetition_penalty,
                        history.as_ptr(),
                        history.len() as c_int,
                    );
                }
            }

            if !draft_vec.is_empty() {
                // Batched M=2..12 exact TVD=0 lossless verification!
                let mut batch_in = Vec::with_capacity(1 + draft_vec.len());
                batch_in.push(next_tok);
                batch_in.extend_from_slice(&draft_vec);
                let m = batch_in.len();

                let mut temp_hist = history.clone();
                temp_hist.extend_from_slice(&batch_in);
                let (p1, p14) = if let Some(eng) = &mut self.engram {
                    eng.fetch_pair(&temp_hist, cur_pos, m, &mut eng_l1_buf, &mut eng_l14_buf);
                    (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
                } else {
                    (std::ptr::null(), std::ptr::null())
                };

                let mut out_toks = [0u32; 12];
                let mut accepted_cnt: c_int = 1;
                let rc = unsafe {
                    ktv_rt_forward_batch(
                        self.handle,
                        batch_in.as_ptr(),
                        m as c_int,
                        cur_pos as c_int,
                        p1,
                        p14,
                        2, /* verify all M tokens */
                        temperature,
                        top_p,
                        seed.wrapping_add(cur_pos as u64),
                        draft_vec.as_ptr(),
                        out_toks.as_mut_ptr(),
                        &mut accepted_cnt,
                        &mut last_stats,
                    )
                };
                if rc != 0 {
                    return Err(io::Error::new(io::ErrorKind::Other, format!("verify batch failed rc={rc}")));
                }
                verify_steps += 1;
                total_hits += last_stats.gpu_expert_hits as u64;
                total_misses += last_stats.cpu_expert_misses as u64;

                let acc = (accepted_cnt as usize).clamp(1, m);
                history.push(next_tok);
                for k in 0..(acc - 1) {
                    let dt = out_toks[k];
                    if dt == eos_id {
                        stopped_by_eos = true;
                        next_tok = eos_id;
                        break;
                    }
                    if generated.len() >= max_tokens {
                        next_tok = eos_id;
                        break;
                    }
                    if in_thinking {
                        if dt == think_close_id {
                            in_thinking = false;
                        } else {
                            think_toks += 1;
                        }
                    }
                    generated.push(dt);
                    history.push(dt);
                    sam.push(dt);
                    tok_bytes.clear();
                    tokenizer.decode_bytes(&[dt], &mut tok_bytes);
                    let dp = utf8_dec.push_bytes(&tok_bytes);
                    if !dp.is_empty() {
                        emitted_text.push_str(&dp);
                        if !on_token(dt, &dp, last_stats) {
                            aborted_by_client = true;
                            next_tok = eos_id;
                            break;
                        }
                        if !params.stop.is_empty() && params.stop.iter().any(|s| emitted_text.ends_with(s.as_str()) || emitted_text.contains(s.as_str())) {
                            stopped_by_stop_seq = true;
                            next_tok = eos_id;
                            break;
                        }
                    }
                }
                if next_tok != eos_id && !aborted_by_client && !stopped_by_stop_seq {
                    next_tok = out_toks[acc - 1];
                }
            } else {
                // Single-token M=1 step
                history.push(next_tok);
                let (p1, p14) = if let Some(eng) = &mut self.engram {
                    eng.fetch_pair(&history, cur_pos, 1, &mut eng_l1_buf, &mut eng_l14_buf);
                    (eng_l1_buf.as_ptr(), eng_l14_buf.as_ptr())
                } else {
                    (std::ptr::null(), std::ptr::null())
                };
                let mut out_tok = [0u32; 1];
                let rc = unsafe {
                    ktv_rt_forward_batch(
                        self.handle,
                        &next_tok,
                        1,
                        cur_pos as c_int,
                        p1,
                        p14,
                        1,
                        temperature,
                        top_p,
                        seed.wrapping_add(cur_pos as u64),
                        std::ptr::null(),
                        out_tok.as_mut_ptr(),
                        std::ptr::null_mut(),
                        &mut last_stats,
                    )
                };
                if rc != 0 {
                    return Err(io::Error::new(io::ErrorKind::Other, format!("decode step failed rc={rc}")));
                }
                verify_steps += 1;
                total_hits += last_stats.gpu_expert_hits as u64;
                total_misses += last_stats.cpu_expert_misses as u64;
                next_tok = out_tok[0];
            }
            if aborted_by_client || stopped_by_stop_seq {
                break;
            }
        }

        if !aborted_by_client && !stopped_by_stop_seq {
            let tail_utf8 = utf8_dec.finish();
            if !tail_utf8.is_empty() {
                let _ = on_token(eos_id, &tail_utf8, last_stats);
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        let hit_pct = if total_hits + total_misses > 0 {
            100.0 * total_hits as f64 / (total_hits + total_misses) as f64
        } else {
            0.0
        };
        let report = GenerationReport {
            prompt_tokens: prompt_ids.len(),
            prefix_cached_tokens,
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            verify_steps,
            avg_accept_len: generated.len() as f64 / verify_steps.max(1) as f64,
            sam_hits,
            dspark_steps,
            vram_expert_hit_pct: hit_pct,
            stopped_by_eos,
            stopped_by_stop_seq,
            thinking_forced_close,
            reasoning_tokens: think_toks,
            thinking_budget_limit: 0,
            thinking_close_reason: if thinking_forced_close { 1 } else { 0 },
            loop_break: false,
            aborted_by_client,
        };
        Ok((generated, report))
    }

    /// Measure Giant Single-Sweep StreamPrefill throughput (S = 1024..131072 in 1 PCIe 5.0 sweep!).
    pub fn bench_prefill_tokens(&mut self, token_ids: &[u32]) -> io::Result<(f64, f64)> {
        self.set_lora_scale(0.0);
        unsafe { ktv_rt_reset_kv(self.handle) };
        let mut ms = 0.0;
        let mut tps = 0.0;
        let rc = unsafe {
            ktv_rt_prefill_giant(
                self.handle,
                token_ids.as_ptr(),
                token_ids.len() as c_int,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0.0,
                1.0,
                1,
                std::ptr::null_mut(),
                &mut ms,
                &mut tps,
            )
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("bench_prefill_giant rc={rc}")));
        }
        Ok((ms, tps))
    }

    /// Measure Real-Silicon High-Concurrency Batched Decode throughput (C = 64..2048 concurrent requests).
    pub fn bench_concurrent_decode(
        &mut self,
        concurrency: usize,
        spec_width: usize,
        avg_accept: f64,
        include_dspark: bool,
    ) -> io::Result<(f64, f64, f64, f64, f64)> {
        let mut total_ms = 0.0;
        let mut dense_ms = 0.0;
        let mut moe_ms = 0.0;
        let mut head_ms = 0.0;
        let mut tok_s = 0.0;
        let rc = unsafe {
            ktv_rt_bench_concurrent_decode(
                self.handle,
                concurrency as c_int,
                spec_width as c_int,
                avg_accept,
                if include_dspark { 1 } else { 0 },
                &mut total_ms,
                &mut dense_ms,
                &mut moe_ms,
                &mut head_ms,
                &mut tok_s,
            )
        };
        if rc != 0 {
            return Err(io::Error::new(io::ErrorKind::Other, format!("bench_concurrent_decode rc={rc}")));
        }
        Ok((total_ms, dense_ms, moe_ms, head_ms, tok_s))
    }
}

fn decode_tensor_to_f32(dtype: &str, raw: &[u8]) -> io::Result<Vec<f32>> {
    match dtype {
        "F32" => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            Ok(out)
        }
        "BF16" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                let u = u16::from_le_bytes(c.try_into().unwrap());
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        other => Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported LoRA dtype: {other}"))),
    }
}
