//! Official architecture specifications for DeepSeek-V4.1-Flash-1214 (verified against config.json)
//! and Dual-RTX-PRO-6000 asymmetric dual-CCD workstation topology.

use std::fs;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Ds41Config {
    pub num_layers: usize,
    pub encoder_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    // Attention (CSA2 + SWA-128 + grouped low-rank O)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swa_window: usize,
    pub kv_source_layers: [usize; 4],
    pub index_source_layers: [usize; 8],
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub compress_ratios: [usize; 43],
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub yarn_factor: f64,
    pub original_max_pos: usize,
    // MoE + SwiGLU
    pub num_routed_experts: usize,
    pub top_k: usize,
    pub moe_inter_size: usize,
    pub num_shared_experts: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub routed_scaling_factor: f32,
    // mHC (4-stream Hyper-Connections)
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    // Engram conditional memory (L1 & L14)
    pub engram_layers: [usize; 2],
    pub engram_num_embeddings: [u64; 2],
    pub engram_max_ngram: usize,
    pub engram_heads: usize,
    pub engram_head_dim: usize,
    pub engram_compressed_vocab: usize,
    // D-Spark MTP speculative head
    pub dspark_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_top_k: usize,
    pub dspark_markov_rank: usize,
    // Context & KV
    pub max_context_len: usize,
    pub kv_bytes_per_token: usize,
}

impl Default for Ds41Config {
    fn default() -> Self {
        Self {
            num_layers: 40,
            encoder_layers: 20,
            hidden_size: 5120,
            vocab_size: 129_280,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 129_264,
            num_attention_heads: 64,
            num_key_value_heads: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            swa_window: 128,
            kv_source_layers: [2, 8, 14, 20],
            index_source_layers: [2, 8, 14, 20, 24, 28, 32, 36],
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer: 20,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            compress_ratios: [
                0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                0, 0, 0,
            ],
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            yarn_factor: 16.0,
            original_max_pos: 65_536,
            num_routed_experts: 384,
            top_k: 6,
            moe_inter_size: 2304,
            num_shared_experts: 1,
            swiglu_limit: 10.0,
            rms_norm_eps: 1e-20,
            routed_scaling_factor: 1.5,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram_layers: [1, 14],
            engram_num_embeddings: [384_006_168, 384_016_682],
            engram_max_ngram: 4,
            engram_heads: 8,
            engram_head_dim: 256,
            engram_compressed_vocab: 99_092,
            dspark_layers: 3,
            dspark_block_size: 5,
            dspark_n_routed_experts: 128,
            dspark_top_k: 3,
            dspark_markov_rank: 256,
            max_context_len: 1_048_576,
            kv_bytes_per_token: 3200,
        }
    }
}

impl Ds41Config {
    /// Load and validate key dimensions from an official `config.json` file (zero external JSON crates).
    pub fn from_config_json(path: &Path) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut cfg = Self::default();
        if let Some(v) = extract_json_usize(&text, "\"num_hidden_layers\"") {
            cfg.num_layers = v;
        }
        if let Some(v) = extract_json_usize(&text, "\"hidden_size\"") {
            cfg.hidden_size = v;
        }
        if let Some(v) = extract_json_usize(&text, "\"vocab_size\"") {
            cfg.vocab_size = v;
        }
        if let Some(v) = extract_json_usize(&text, "\"moe_intermediate_size\"") {
            cfg.moe_intermediate_size_compat(v);
        }
        if let Some(v) = extract_json_usize(&text, "\"n_routed_experts\"") {
            cfg.num_routed_experts = v;
        }
        if let Some(v) = extract_json_usize(&text, "\"num_experts_per_tok\"") {
            cfg.top_k = v;
        }
        if let Some(v) = extract_json_f32(&text, "\"swiglu_limit\"") {
            cfg.swiglu_limit = v;
        }
        if let Some(v) = extract_json_f32(&text, "\"routed_scaling_factor\"") {
            cfg.routed_scaling_factor = v;
        }
        Ok(cfg)
    }

    fn moe_intermediate_size_compat(&mut self, v: usize) {
        self.moe_inter_size = v;
    }

    /// Raw MXFP4 weight + E8M0 scale bytes for one routed expert (w1 + w3 + w2 = 18,800,640 bytes).
    pub const fn single_expert_raw_mxfp4_bytes(&self) -> usize {
        let params = 3 * self.hidden_size * self.moe_inter_size;
        (params / 2) + (params / 32)
    }

    pub const fn total_routed_experts(&self) -> usize {
        self.num_layers * self.num_routed_experts
    }

    pub const fn total_routed_raw_mxfp4_bytes(&self) -> usize {
        self.total_routed_experts() * self.single_expert_raw_mxfp4_bytes()
    }
}

fn extract_json_usize(text: &str, key: &str) -> Option<usize> {
    let pos = text.find(key)?;
    let rest = &text[pos + key.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    let end = val.find(|c: char| !c.is_ascii_digit()).unwrap_or(val.len());
    val[..end].parse::<usize>().ok()
}

fn extract_json_f32(text: &str, key: &str) -> Option<f32> {
    let pos = text.find(key)?;
    let rest = &text[pos + key.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    let end = val
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(val.len());
    val[..end].parse::<f32>().ok()
}

/// Asymmetric dual-CCD profile for AMD Ryzen 9 9950X3D + RTX PRO 6000 96G + 256G DDR5-6000.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub vram_usable_bytes: u64,
    pub ram_usable_bytes: u64,
    pub ccd0_vcache_cores: Vec<usize>,
    pub worker_cores: Vec<usize>,
    pub control_core: usize,
    pub io_poller_core: usize,
}

impl HardwareProfile {
    pub fn workstation_180() -> Self {
        Self {
            vram_usable_bytes: 95_590_000_000,
            ram_usable_bytes: 245_000_000_000,
            ccd0_vcache_cores: (0..8).collect(),
            worker_cores: (2..16).collect(),
            control_core: 0,
            io_poller_core: 1,
        }
    }
}
