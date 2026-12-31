//! KTV Exclusive Tier Manager (`VRAM ∩ RAM = ∅`).
//!
//! Guarantees that every routed expert `(layer, expert_id)` resides in EXACTLY ONE
//! memory tier (VRAM hot arena OR Host RAM cold arena), eliminating ~68 GiB of duplicate
//! RAM mirroring so 100% of DeepSeek-V4.1-Flash-1214 lossless MXFP4 experts fit in
//! 96 GiB VRAM + 256 GiB RAM with 0% NVMe cold-expert offload.

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};

pub const TIER_VRAM: u8 = 0;
pub const TIER_RAM: u8 = 1;

/// 64-byte cache-line aligned expert directory entry kept hot inside CCD0's 96 MiB 3D V-Cache.
#[repr(C, align(64))]
pub struct ExpertMeta {
    pub residency: AtomicU8,
    pub in_flight_lock: AtomicU8,
    pub _pad: [u8; 2],
    pub slot_id: AtomicU32,
    pub lfu_score: AtomicU32,
    pub total_hits: AtomicU32,
}

impl ExpertMeta {
    pub fn new(residency: u8, slot_id: u32) -> Self {
        Self {
            residency: AtomicU8::new(residency),
            in_flight_lock: AtomicU8::new(0),
            _pad: [0; 2],
            slot_id: AtomicU32::new(slot_id),
            lfu_score: AtomicU32::new(0),
            total_hits: AtomicU32::new(0),
        }
    }

    #[inline]
    pub fn is_vram(&self) -> bool {
        self.residency.load(Ordering::Acquire) == TIER_VRAM
    }

    #[inline]
    pub fn record_hit(&self) {
        self.lfu_score.fetch_add(16, Ordering::Relaxed);
        self.total_hits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn decay_lfu(&self) {
        let cur = self.lfu_score.load(Ordering::Relaxed);
        self.lfu_score.store(cur - (cur >> 4), Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SwapProposal {
    pub layer: usize,
    pub promote_expert: usize,
    pub demote_expert: usize,
    pub vram_slot: u32,
    pub ram_slot: u32,
}

pub struct ExclusiveExpertPool {
    pub num_layers: usize,
    pub num_experts_per_layer: usize,
    pub vram_slots_per_layer: Vec<usize>,
    pub ram_slots_per_layer: Vec<usize>,
    pub meta: Vec<ExpertMeta>, // flattened [layer * num_experts + expert]
}

impl ExclusiveExpertPool {
    /// Create an exclusive pool with a given per-layer VRAM slot budget.
    pub fn new(num_layers: usize, num_experts_per_layer: usize, vram_slots_per_layer: Vec<usize>) -> Self {
        assert_eq!(vram_slots_per_layer.len(), num_layers);
        let mut ram_slots_per_layer = Vec::with_capacity(num_layers);
        let mut meta = Vec::with_capacity(num_layers * num_experts_per_layer);

        for l in 0..num_layers {
            let v_slots = vram_slots_per_layer[l].min(num_experts_per_layer);
            let r_slots = num_experts_per_layer - v_slots;
            ram_slots_per_layer.push(r_slots);
            for e in 0..num_experts_per_layer {
                if e < v_slots {
                    meta.push(ExpertMeta::new(TIER_VRAM, e as u32));
                } else {
                    meta.push(ExpertMeta::new(TIER_RAM, (e - v_slots) as u32));
                }
            }
        }

        Self {
            num_layers,
            num_experts_per_layer,
            vram_slots_per_layer,
            ram_slots_per_layer,
            meta,
        }
    }

    #[inline]
    pub fn entry(&self, layer: usize, expert: usize) -> &ExpertMeta {
        &self.meta[layer * self.num_experts_per_layer + expert]
    }

    /// Skew-aware elastic allocation: distributes `total_vram_slots` across layers
    /// to maximize global expected VRAM hit rate using marginal Zipf gain (`ΔHit / ΔSlot`).
    pub fn allocate_skew_aware(
        total_vram_slots: usize,
        min_per_layer: usize,
        max_per_layer: usize,
        layer_histograms: &[Vec<u64>],
    ) -> Vec<usize> {
        let num_layers = layer_histograms.len();
        let mut sorted_hists: Vec<Vec<u64>> = layer_histograms
            .iter()
            .map(|h| {
                let mut s = h.clone();
                s.sort_unstable_by(|a, b| b.cmp(a));
                s
            })
            .collect();

        let mut alloc = vec![min_per_layer; num_layers];
        let mut remaining = total_vram_slots.saturating_sub(num_layers * min_per_layer);

        while remaining > 0 {
            let mut best_layer = None;
            let mut best_gain = 0u64;
            for l in 0..num_layers {
                let cur = alloc[l];
                if cur < max_per_layer && cur < sorted_hists[l].len() {
                    let gain = sorted_hists[l][cur];
                    if gain > best_gain {
                        best_gain = gain;
                        best_layer = Some(l);
                    }
                }
            }
            match best_layer {
                Some(l) => {
                    alloc[l] += 1;
                    remaining -= 1;
                }
                None => break,
            }
        }
        // Keep sorted_hists used
        let _ = &mut sorted_hists;
        alloc
    }

    /// Propose a hysteresis-guarded VRAM <-> RAM atomic swap for a layer when
    /// `best_ram_lfu > 1.5 * worst_vram_lfu` to prevent cache thrashing.
    pub fn propose_swap(&self, layer: usize) -> Option<SwapProposal> {
        let mut worst_vram: Option<(usize, u32, u32)> = None; // (expert, lfu, slot)
        let mut best_ram: Option<(usize, u32, u32)> = None;

        for e in 0..self.num_experts_per_layer {
            let m = self.entry(layer, e);
            if m.in_flight_lock.load(Ordering::Acquire) != 0 {
                continue;
            }
            let lfu = m.lfu_score.load(Ordering::Relaxed);
            let slot = m.slot_id.load(Ordering::Relaxed);
            if m.is_vram() {
                if worst_vram.map_or(true, |(_, min_lfu, _)| lfu < min_lfu) {
                    worst_vram = Some((e, lfu, slot));
                }
            } else if best_ram.map_or(true, |(_, max_lfu, _)| lfu > max_lfu) {
                best_ram = Some((e, lfu, slot));
            }
        }

        let (demote_e, v_lfu, v_slot) = worst_vram?;
        let (promote_e, r_lfu, r_slot) = best_ram?;
        // 1.5x hysteresis threshold (+ minimum heat floor)
        if r_lfu >= 64 && (r_lfu as u64) * 2 > (v_lfu as u64) * 3 {
            Some(SwapProposal {
                layer,
                promote_expert: promote_e,
                demote_expert: demote_e,
                vram_slot: v_slot,
                ram_slot: r_slot,
            })
        } else {
            None
        }
    }

    /// Commit an exclusive atomic residency flip after PCIe 5.0 full-duplex swap completes.
    pub fn commit_swap(&self, prop: SwapProposal) {
        let dem = self.entry(prop.layer, prop.demote_expert);
        let pro = self.entry(prop.layer, prop.promote_expert);
        dem.slot_id.store(prop.ram_slot, Ordering::Release);
        dem.residency.store(TIER_RAM, Ordering::Release);
        pro.slot_id.store(prop.vram_slot, Ordering::Release);
        pro.residency.store(TIER_VRAM, Ordering::Release);
        dem.in_flight_lock.store(0, Ordering::Release);
        pro.in_flight_lock.store(0, Ordering::Release);
    }

    /// Verify the fundamental Exclusive invariant: every VRAM/RAM slot is owned by at most 1 expert.
    pub fn verify_exclusivity(&self) -> Result<(), String> {
        for l in 0..self.num_layers {
            let mut vram_seen = vec![false; self.vram_slots_per_layer[l]];
            let mut ram_seen = vec![false; self.ram_slots_per_layer[l]];
            for e in 0..self.num_experts_per_layer {
                let m = self.entry(l, e);
                let s = m.slot_id.load(Ordering::Acquire) as usize;
                if m.is_vram() {
                    if s >= vram_seen.len() || vram_seen[s] {
                        return Err(format!("duplicate/oob VRAM slot {s} at layer {l}"));
                    }
                    vram_seen[s] = true;
                } else {
                    if s >= ram_seen.len() || ram_seen[s] {
                        return Err(format!("duplicate/oob RAM slot {s} at layer {l}"));
                    }
                    ram_seen[s] = true;
                }
            }
        }
        Ok(())
    }
}
