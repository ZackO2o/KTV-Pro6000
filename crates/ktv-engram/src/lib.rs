//! KTV Engram 44 GiB RAM Hot Row Cache + 4-Ring io_uring O_DIRECT Prefetch Bridge.

use std::collections::HashMap;

/// Fast deterministic SplitMix64 hash for multi-head Engram n-gram keys.
#[inline]
pub fn hash_ngram(tokens: &[u32], head: usize, table_rows: u64) -> u64 {
    let mut x = (head as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
    for &t in tokens {
        x ^= (t as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
    }
    x % table_rows
}

/// Software RAM hot-row cache (sized up to 44 GiB on node 180) fronting NVMe Engram shards.
pub struct EngramRamCache {
    pub row_bytes: usize,
    pub capacity_rows: usize,
    index: HashMap<u64, usize>,
    data: Vec<u8>,
    next_evict: usize,
    pub hits: u64,
    pub misses: u64,
}

impl EngramRamCache {
    pub fn new(capacity_rows: usize, row_bytes: usize) -> Self {
        Self {
            row_bytes,
            capacity_rows,
            index: HashMap::with_capacity(capacity_rows.min(1 << 20)),
            data: vec![0u8; capacity_rows * row_bytes],
            next_evict: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn get(&mut self, row_id: u64) -> Option<&[u8]> {
        if let Some(&slot) = self.index.get(&row_id) {
            self.hits += 1;
            let off = slot * self.row_bytes;
            Some(&self.data[off..off + self.row_bytes])
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, row_id: u64, row_data: &[u8]) {
        assert_eq!(row_data.len(), self.row_bytes);
        if self.capacity_rows == 0 {
            return;
        }
        let slot = if let Some(&s) = self.index.get(&row_id) {
            s
        } else {
            let s = self.next_evict;
            self.next_evict = (self.next_evict + 1) % self.capacity_rows;
            self.index.insert(row_id, s);
            s
        };
        let off = slot * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(row_data);
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }
    }
}
