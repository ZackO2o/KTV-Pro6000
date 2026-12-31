//! KTV DeepSeek-V4.1-Flash-1214 Heterogeneous Model Runtime & Native FFI Bridge.

pub mod engine;
#[cfg(target_os = "linux")]
pub mod runtime;
pub mod tier_kv;

use std::os::raw::{c_char, c_double, c_float, c_int};

pub const KTV_MAX_SPEC_TOKENS: usize = 12;
pub const KTV_TOP_K: usize = 6;
pub const KTV_HIDDEN_SIZE: usize = 5120;
pub const KTV_INTER_SIZE: usize = 2304;

#[repr(C, align(64))]
pub struct KtvGraphMailbox {
    pub seq_gpu: u64,
    pub layer_id: u32,
    pub n_tokens: u32,
    pub hidden_size: u32,
    pub inter_size: u32,
    pub top_k: u32,
    pub stop_flag: u32,
    pub _pad0: [u8; 32],

    pub seq_cpu: u64,
    pub cpu_cycles_last: u64,
    pub cpu_unique_experts_last: u32,
    pub _pad1_u32: u32,
    pub _pad1: [u8; 40],

    pub expert_ids: [[u16; KTV_TOP_K]; KTV_MAX_SPEC_TOKENS],
    pub is_cpu: [[u8; KTV_TOP_K]; KTV_MAX_SPEC_TOKENS],
    pub weights: [[f32; KTV_TOP_K]; KTV_MAX_SPEC_TOKENS],

    pub hidden_in: [[f32; KTV_HIDDEN_SIZE]; KTV_MAX_SPEC_TOKENS],
    pub hidden_out: [[f32; KTV_HIDDEN_SIZE]; KTV_MAX_SPEC_TOKENS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KtvMxfp4ExpertPtrs {
    pub gate_fp4: *const u8,
    pub gate_scales: *const u8,
    pub up_fp4: *const u8,
    pub up_scales: *const u8,
    pub down_fp4: *const u8,
    pub down_scales: *const u8,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KtvHwBaseline {
    pub vram_copy_gbps: c_double,
    pub pcie_h2d_gbps: c_double,
    pub pcie_d2h_gbps: c_double,
    pub pcie_bidir_total_gbps: c_double,
    pub sm_major: c_int,
    pub sm_minor: c_int,
    pub vram_total_bytes: usize,
    pub vram_free_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KtvHeteroBenchResult {
    pub ok: c_int,
    pub avg_step_ms: c_double,
    pub min_step_ms: c_double,
    pub max_abs_err: c_double,
    pub cos_sim: c_double,
    pub gpu_unique_experts: u32,
    pub cpu_unique_experts: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KtvOpsVerifyResult {
    pub ok: c_int,
    pub rmsnorm_err: c_double,
    pub fp8_gemm_cos: c_double,
    pub mhc_rowsum_err: c_double,
    pub mhc_colsum_err: c_double,
    pub rope_inv_err: c_double,
    pub router_weight_sum: c_double,
    pub attn_sink_sum: c_double,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KtvLoraVerifyResult {
    pub ok: c_int,
    pub dynamic_cos: c_double,
    pub dynamic_max_err: c_double,
    pub dynamic_40l_ms: c_double,
    pub merge_cos: c_double,
    pub merge_max_err: c_double,
    pub merge_40l_ms: c_double,
}

pub enum KtvZen5Pool {}
pub enum KtvEngramUring {}

#[cfg(target_os = "linux")]
extern "C" {
    pub fn ktv_zen5_pool_create(num_workers: c_int, first_core: c_int) -> *mut KtvZen5Pool;
    pub fn ktv_zen5_pool_destroy(pool: *mut KtvZen5Pool);

    pub fn ktv_zen5_mxfp4_gemm(
        pool: *mut KtvZen5Pool,
        fp4_packed: *const u8,
        scales_e8m0: *const u8,
        x: *const c_float,
        y: *mut c_float,
        m_tokens: c_int,
        out_dim: c_int,
        in_dim: c_int,
    );

    pub fn ktv_zen5_mxfp4_expert_swiglu(
        pool: *mut KtvZen5Pool,
        expert: *const KtvMxfp4ExpertPtrs,
        x_ptrs: *const *const c_float,
        weights: *const c_float,
        out_ptrs: *const *mut c_float,
        m_tokens: c_int,
        hidden_size: c_int,
        inter_size: c_int,
    );

    pub fn ktv_zen5_mailbox_poller_start(
        pool: *mut KtvZen5Pool,
        ram_experts: *const KtvMxfp4ExpertPtrs,
        num_experts: c_int,
        mbox: *mut KtvGraphMailbox,
        poller_core: c_int,
    ) -> c_int;
    pub fn ktv_zen5_mailbox_poller_stop(pool: *mut KtvZen5Pool, mbox: *mut KtvGraphMailbox);

    pub fn ktv_zen5_measure_stream_gbps(
        pool: *mut KtvZen5Pool,
        bytes_total: usize,
        iters: c_int,
    ) -> c_double;

    pub fn ktv_zen5_scale2b_unpack(
        groups: *const ktv_core::mxfp4::Scale2bGroupHeader,
        num_groups: c_int,
        escapes: *const ktv_core::mxfp4::Scale2bEscape,
        out_scales: *mut u8,
        num_blocks: usize,
    );

    pub fn ktv_cuda_measure_hw_baseline(out: *mut KtvHwBaseline) -> c_int;
    pub fn ktv_cuda_bench_stream_prefill_gbps(layer_cold_bytes: usize, num_layers_sim: c_int) -> c_double;
    pub fn ktv_cuda_verify_ds41_ops() -> KtvOpsVerifyResult;
    pub fn ktv_cuda_verify_lora_sm120() -> KtvLoraVerifyResult;
    pub fn ktv_cuda_alloc_mailbox() -> *mut KtvGraphMailbox;
    pub fn ktv_cuda_free_mailbox(mbox: *mut KtvGraphMailbox);

    pub fn ktv_cuda_run_graph_hetero_moe(
        mbox: *mut KtvGraphMailbox,
        host_hot_experts: *const KtvMxfp4ExpertPtrs,
        num_hot_experts: c_int,
        host_hidden_in: *const c_float,
        ref_out: *const c_float,
        n_tokens: c_int,
        hidden_size: c_int,
        inter_size: c_int,
        warmup_iters: c_int,
        bench_iters: c_int,
    ) -> KtvHeteroBenchResult;

    pub fn ktv_engram_uring_open(
        file_path: *const c_char,
        num_rings: c_int,
        qd: c_int,
        max_batch_bytes: usize,
    ) -> *mut KtvEngramUring;
    pub fn ktv_engram_uring_close(eng: *mut KtvEngramUring);
    pub fn ktv_engram_uring_read_batch(
        eng: *mut KtvEngramUring,
        file_offsets: *const u64,
        read_len_aligned: u32,
        count: c_int,
        out_concat: *mut u8,
    ) -> i64;
    pub fn ktv_engram_uring_read_rows_256(
        eng: *mut KtvEngramUring,
        weight_base: u64,
        row_ids: *const u64,
        count: c_int,
        out_256_concat: *mut u8,
        out_ok: *mut u8,
    ) -> c_int;
}
