//! KTV CSA2 + SWA-128 Elastic KV Page Pool & Radix Prefix Index.
//!
//! DeepSeek-V4.1-Flash-1214 stores full KV only at 4 encoder source layers ([2, 8, 14, 20])
//! at 3.125 KiB/token (~3.125 GiB per 1M tokens) plus fixed 128-token SWA ring buffers.

use std::collections::HashMap;

pub const KV_PAGE_TOKENS: usize = 64;
pub const KV_BYTES_PER_TOKEN: usize = 3200; // 3.125 KiB
pub const KV_BYTES_PER_PAGE: usize = KV_PAGE_TOKENS * KV_BYTES_PER_TOKEN; // 200 KiB/page

#[derive(Debug, Clone)]
pub struct RadixNode {
    pub page_id: u32,
    pub ref_count: u32,
    pub last_touch: u64,
    pub children: HashMap<u64, usize>, // hash of 64-token chunk -> node idx
}

pub struct KvPool {
    pub total_pages: usize,
    free_pages: Vec<u32>,
    nodes: Vec<RadixNode>,
    tick: u64,
}

impl KvPool {
    /// Initialize a KV pool sized for `max_tokens` (e.g. 1_048_576 => 16,384 pages = 3.125 GiB).
    pub fn new(max_tokens: usize) -> Self {
        let total_pages = max_tokens.div_ceil(KV_PAGE_TOKENS);
        let free_pages = (0..total_pages as u32).rev().collect();
        let root = RadixNode {
            page_id: u32::MAX,
            ref_count: 1,
            last_touch: 0,
            children: HashMap::new(),
        };
        Self {
            total_pages,
            free_pages,
            nodes: vec![root],
            tick: 0,
        }
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn vram_budget_bytes(&self) -> usize {
        self.total_pages * KV_BYTES_PER_PAGE
    }

    pub fn alloc_page(&mut self) -> Option<u32> {
        self.tick += 1;
        self.free_pages.pop()
    }

    pub fn free_page(&mut self, page_id: u32) {
        self.free_pages.push(page_id);
    }

    /// Match longest cached 64-token page prefix with `kv_salt` isolation (prevents KV bleed across LoRA modes).
    pub fn match_prefix_salted(&mut self, kv_salt: u64, page_hashes: &[u64]) -> Vec<u32> {
        self.tick += 1;
        let mut cur = 0usize;
        let mut matched = Vec::new();
        for &h in page_hashes {
            let key = h ^ kv_salt;
            if let Some(&next) = self.nodes[cur].children.get(&key) {
                self.nodes[next].last_touch = self.tick;
                matched.push(self.nodes[next].page_id);
                cur = next;
            } else {
                break;
            }
        }
        matched
    }

    /// Match longest cached 64-token page prefix in O(len / 64).
    pub fn match_prefix(&mut self, page_hashes: &[u64]) -> Vec<u32> {
        self.match_prefix_salted(0, page_hashes)
    }

    pub fn insert_prefix_salted(&mut self, kv_salt: u64, page_hashes: &[u64], pages: &[u32]) {
        assert_eq!(page_hashes.len(), pages.len());
        self.tick += 1;
        let mut cur = 0usize;
        for (&h, &pid) in page_hashes.iter().zip(pages.iter()) {
            let key = h ^ kv_salt;
            if let Some(&next) = self.nodes[cur].children.get(&key) {
                self.nodes[next].last_touch = self.tick;
                cur = next;
            } else {
                let idx = self.nodes.len();
                self.nodes.push(RadixNode {
                    page_id: pid,
                    ref_count: 1,
                    last_touch: self.tick,
                    children: HashMap::new(),
                });
                self.nodes[cur].children.insert(key, idx);
                cur = idx;
            }
        }
    }

    pub fn insert_prefix(&mut self, page_hashes: &[u64], pages: &[u32]) {
        self.insert_prefix_salted(0, page_hashes, pages);
    }
}
