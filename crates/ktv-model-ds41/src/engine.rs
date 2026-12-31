//! KTV DeepSeek-V4.1-Flash-1214 End-to-End Heterogeneous Engine Scaffold.
//!
//! Connects official `config.json`, 48-shard Exclusive VRAM/RAM/NVMe weight planner,
//! zero-dependency BPE tokenizer, CSA2 1M KV pool, 44 GiB Engram cache, CCD0 SAM Recall,
//! and the 40-layer mHC + CSA2/SWA + GraphMailbox MoE execution pipeline.

use ktv_core::config::{Ds41Config, HardwareProfile};
use ktv_core::loader::{PlacementSummary, ShardIndex};
use ktv_core::tokenizer::KtvTokenizer;
use ktv_engram::EngramRamCache;
use ktv_kv::KvPool;
use ktv_lora::{LoraAdapter, LoraMode};
use ktv_spec::SuffixAutomaton;
use ktv_tier::ExclusiveExpertPool;
use std::io;
use std::path::{Path, PathBuf};

pub struct KtvDs41Engine {
    pub model_dir: PathBuf,
    pub config: Ds41Config,
    pub hw: HardwareProfile,
    pub tokenizer: Option<KtvTokenizer>,
    pub shard_index: Option<ShardIndex>,
    pub placement: Option<PlacementSummary>,
    pub lora: Option<LoraAdapter>,
    pub expert_pool: ExclusiveExpertPool,
    pub kv_pool: KvPool,
    pub engram_cache: EngramRamCache,
    pub sam_recall: SuffixAutomaton,
}

impl KtvDs41Engine {
    /// Initialize KTV engine from a DeepSeek-V4.1-Flash-1214 model directory.
    /// Safe to invoke even while large shards are still downloading (dry-runs full 48-shard plan).
    pub fn init_from_dir(model_dir: &Path, total_vram_slots: usize) -> io::Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let config = if cfg_path.exists() {
            Ds41Config::from_config_json(&cfg_path)?
        } else {
            Ds41Config::default()
        };

        let hw = HardwareProfile::workstation_180();

        // Initial uniform-to-skewed VRAM hot-slot budget across 40 layers (~98 slots/layer = ~68 GiB)
        let base_slots = total_vram_slots / config.num_layers;
        let rem = total_vram_slots % config.num_layers;
        let mut vram_slots = vec![base_slots; config.num_layers];
        for s in vram_slots.iter_mut().take(rem) {
            *s += 1;
        }

        let expert_pool = ExclusiveExpertPool::new(
            config.num_layers,
            config.num_routed_experts,
            vram_slots.clone(),
        );
        let kv_pool = KvPool::new(config.max_context_len);
        // Lightweight cache handle at init; expanded to 44 GiB when shards 00047/00048 mount
        let engram_cache = EngramRamCache::new(4096, config.engram_head_dim);
        let sam_recall = SuffixAutomaton::new(16_384);

        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = if tok_path.exists() {
            Some(KtvTokenizer::from_tokenizer_json(&tok_path)?)
        } else {
            None
        };

        let idx_path = model_dir.join("model.safetensors.index.json");
        let (shard_index, placement) = if idx_path.exists() {
            let idx = ShardIndex::open(model_dir)?;
            let plan = idx.plan_exclusive(&config, &vram_slots);
            (Some(idx), Some(plan))
        } else {
            (None, None)
        };

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            config,
            hw,
            tokenizer,
            shard_index,
            placement,
            lora: None,
            expert_pool,
            kv_pool,
            engram_cache,
            sam_recall,
        })
    }

    /// Attach a single uncensored PEFT LoRA adapter (`merge` or `dynamic` mode) with KV salt isolation.
    pub fn attach_lora(&mut self, adapter_dir: &Path, mode: LoraMode, scale: f32) -> io::Result<()> {
        let adapter = LoraAdapter::open(adapter_dir, mode, scale)?;
        self.lora = Some(adapter);
        Ok(())
    }

    pub fn active_kv_salt(&self) -> u64 {
        self.lora.as_ref().map_or(0, |l| l.kv_salt)
    }

    pub fn is_weights_complete(&self) -> bool {
        self.placement
            .as_ref()
            .map_or(false, |p| p.shards_total > 0 && p.shards_present == p.shards_total)
    }

    pub fn status_json(&self) -> String {
        let (present, total, dl, hot_e, cold_e, vram_g, ram_g) = match &self.placement {
            Some(p) => (
                p.shards_present,
                p.shards_total,
                p.shards_downloading,
                p.vram_hot_experts,
                p.ram_cold_experts,
                p.est_vram_hot_gib,
                p.est_ram_cold_scale2b_gib,
            ),
            None => (0, 48, 0, 0, 0, 0.0, 0.0),
        };
        let vocab = self.tokenizer.as_ref().map_or(0, |t| t.vocab_len());
        let lora_json = match &self.lora {
            Some(l) => format!(
                "{{\"name\":\"{}\",\"mode\":\"{}\",\"scale\":{:.2},\"rank\":{},\"pairs\":{},\"layers\":\"{}-{}\",\"mib\":{:.2},\"kv_salt\":\"{:016x}\"}}",
                l.name, l.mode.as_str(), l.user_scale, l.config.r, l.pairs.len(),
                l.min_layer, l.max_layer, l.total_weight_bytes as f64 / (1024.0 * 1024.0), l.kv_salt
            ),
            None => "null".to_string(),
        };
        format!(
            concat!(
                "{{\"engine\":\"KTV\",\"version\":\"0.2.1-lora\",\"model\":\"deepseek-v4.1-flash-1214\",",
                "\"ready\":{},\"shards_present\":{},\"shards_total\":{},\"shards_downloading\":{},",
                "\"vocab_size\":{},\"exclusive_vram_experts\":{},\"exclusive_ram_experts\":{},",
                "\"est_vram_hot_gib\":{:.2},\"est_ram_cold_scale2b_gib\":{:.2},",
                "\"kv_max_ctx\":{},\"kv_vram_gib\":{:.2},\"lora\":{}}}"
            ),
            self.is_weights_complete(),
            present,
            total,
            dl,
            vocab,
            hot_e,
            cold_e,
            vram_g,
            ram_g,
            self.config.max_context_len,
            self.kv_pool.vram_budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            lora_json
        )
    }
}
