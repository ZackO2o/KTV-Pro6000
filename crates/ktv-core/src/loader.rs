//! 100% original 48-shard Hugging Face `model.safetensors.index.json` parser &
//! Exclusive VRAM/RAM/NVMe Placement Planner for DeepSeek-V4.1-Flash-1214.

use crate::config::Ds41Config;
use crate::safetensors::SafetensorsHeader;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightTier {
    /// Permanent GPU VRAM (backbone, attention, shared experts, mHC, D-Spark, ViT)
    VramPermanent,
    /// Exclusive GPU VRAM hot expert arena (~67.5 GiB, ~3,950 experts)
    VramExclusiveHot,
    /// Exclusive Host RAM cold expert arena (~189 GiB, ~11,410 experts; 0% overlap with VRAM!)
    RamExclusiveCold,
    /// Direct NVMe O_DIRECT io_uring file mapping (189 GiB L1/L14 Engram tables, zero RAM copy!)
    NvmeEngramDirect,
}

#[derive(Debug, Clone)]
pub struct ShardIndex {
    pub model_dir: PathBuf,
    pub total_size_bytes: u64,
    pub weight_map: HashMap<String, String>, // tensor_name -> shard filename
    pub shards: Vec<String>,
}

#[derive(Debug, Default, Clone)]
pub struct PlacementSummary {
    pub total_tensors: usize,
    pub vram_permanent_tensors: usize,
    pub vram_hot_experts: usize,
    pub ram_cold_experts: usize,
    pub nvme_engram_tensors: usize,
    pub shards_present: usize,
    pub shards_total: usize,
    pub shards_downloading: usize,
    pub est_vram_hot_gib: f64,
    pub est_ram_cold_raw_gib: f64,
    pub est_ram_cold_scale2b_gib: f64,
}

impl ShardIndex {
    /// Parse `model.safetensors.index.json` cleanly with zero external JSON crates.
    pub fn open(model_dir: &Path) -> io::Result<Self> {
        let idx_path = model_dir.join("model.safetensors.index.json");
        let text = fs::read_to_string(&idx_path)?;
        let mut total_size_bytes = 0u64;
        if let Some(pos) = text.find("\"total_size\"") {
            let rest = &text[pos + 12..];
            if let Some(c) = rest.find(':') {
                let v = rest[c + 1..].trim_start();
                let e = v.find(|ch: char| !ch.is_ascii_digit()).unwrap_or(v.len());
                total_size_bytes = v[..e].parse::<u64>().unwrap_or(0);
            }
        }

        let mut weight_map = HashMap::with_capacity(100_000);
        let mut shard_set = BTreeMap::new();
        if let Some(wpos) = text.find("\"weight_map\"") {
            let rest = &text[wpos + 12..];
            if let Some(brace) = rest.find('{') {
                parse_str_str_map(&rest[brace..], |k, v| {
                    shard_set.insert(v.clone(), ());
                    weight_map.insert(k, v);
                });
            }
        }

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            total_size_bytes,
            weight_map,
            shards: shard_set.into_keys().collect(),
        })
    }

    /// Classify every tensor into its exact Exclusive tier for the target workstation.
    pub fn classify_tensor(name: &str, vram_slots_per_layer: &[usize]) -> WeightTier {
        // 189 GiB Block-32 FP8 Engram tables stay on NVMe (accessed via 4-ring io_uring + 44 GiB RAM cache)
        if name.contains(".engram.embed.") {
            return WeightTier::NvmeEngramDirect;
        }
        // Routed MoE experts: `layers.{L}.ffn.experts.{E}.w{1,2,3}.{weight,scale}`
        if let Some(rest) = name.strip_prefix("layers.") {
            if let Some((l_str, after_l)) = rest.split_once(".ffn.experts.") {
                if let (Ok(layer), Some((e_str, _))) = (l_str.parse::<usize>(), after_l.split_once('.')) {
                    if let Ok(eid) = e_str.parse::<usize>() {
                        let v_slots = vram_slots_per_layer.get(layer).copied().unwrap_or(0);
                        return if eid < v_slots {
                            WeightTier::VramExclusiveHot
                        } else {
                            WeightTier::RamExclusiveCold
                        };
                    }
                }
            }
        }
        WeightTier::VramPermanent
    }

    /// Dry-run full 48-shard Exclusive placement plan & shard availability check.
    pub fn plan_exclusive(&self, cfg: &Ds41Config, vram_slots_per_layer: &[usize]) -> PlacementSummary {
        let mut sum = PlacementSummary {
            total_tensors: self.weight_map.len(),
            shards_total: self.shards.len(),
            ..Default::default()
        };

        let mut hot_exp_pairs = 0usize;
        let mut cold_exp_pairs = 0usize;

        for name in self.weight_map.keys() {
            match Self::classify_tensor(name, vram_slots_per_layer) {
                WeightTier::VramPermanent => sum.vram_permanent_tensors += 1,
                WeightTier::VramExclusiveHot => {
                    if name.ends_with(".w1.weight") {
                        hot_exp_pairs += 1;
                    }
                }
                WeightTier::RamExclusiveCold => {
                    if name.ends_with(".w1.weight") {
                        cold_exp_pairs += 1;
                    }
                }
                WeightTier::NvmeEngramDirect => sum.nvme_engram_tensors += 1,
            }
        }

        for s in &self.shards {
            let p = self.model_dir.join(s);
            let aria = self.model_dir.join(format!("{s}.aria2"));
            if p.exists() && !aria.exists() {
                sum.shards_present += 1;
            } else if aria.exists() {
                sum.shards_downloading += 1;
            }
        }

        let gib = 1024.0 * 1024.0 * 1024.0;
        let raw_exp = cfg.single_expert_raw_mxfp4_bytes() as f64;
        // Scale2b saves ~70% of E8M0 scale bytes (~0.71 MiB/expert) losslessly (0-ULP)
        let scale2b_exp = raw_exp - (0.70 * ((3 * cfg.hidden_size * cfg.moe_inter_size) / 32) as f64);

        sum.vram_hot_experts = hot_exp_pairs;
        sum.ram_cold_experts = cold_exp_pairs;
        sum.est_vram_hot_gib = (hot_exp_pairs as f64 * raw_exp) / gib;
        sum.est_ram_cold_raw_gib = (cold_exp_pairs as f64 * raw_exp) / gib;
        sum.est_ram_cold_scale2b_gib = (cold_exp_pairs as f64 * scale2b_exp) / gib;
        sum
    }

    /// Read actual safetensors header for any completed shard to verify tensor byte offsets.
    pub fn inspect_shard(&self, shard_name: &str) -> io::Result<SafetensorsHeader> {
        SafetensorsHeader::read_from_path(&self.model_dir.join(shard_name))
    }
}

fn parse_str_str_map<F: FnMut(String, String)>(s: &str, mut cb: F) {
    let bytes = s.as_bytes();
    let mut i = 0;
    if bytes.get(i) != Some(&b'{') {
        return;
    }
    i += 1;
    let read_str = |idx: &mut usize| -> Option<String> {
        while *idx < bytes.len() && bytes[*idx] != b'"' {
            if bytes[*idx] == b'}' {
                return None;
            }
            *idx += 1;
        }
        if *idx >= bytes.len() {
            return None;
        }
        *idx += 1;
        let start = *idx;
        while *idx < bytes.len() && bytes[*idx] != b'"' {
            if bytes[*idx] == b'\\' {
                *idx += 2;
            } else {
                *idx += 1;
            }
        }
        let out = std::str::from_utf8(&bytes[start..*idx]).ok()?.to_string();
        if *idx < bytes.len() {
            *idx += 1;
        }
        Some(out)
    };
    loop {
        let Some(k) = read_str(&mut i) else { break };
        while i < bytes.len() && bytes[i] != b':' {
            i += 1;
        }
        i += 1;
        let Some(v) = read_str(&mut i) else { break };
        cb(k, v);
    }
}
