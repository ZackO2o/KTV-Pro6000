//! 100% original 0-ULP lossless MXFP4 (E2M1 + E8M0) and Scale2b bit-packed codec.
//!
//! Layout of Scale2b (64-block groups = 2048 FP4 weights per group):
//!   - `base`: u8 base E8M0 exponent selected to maximize coverage of `[base, base+2]`
//!   - `deltas`: [u8; 16] containing 64 x 2-bit codes:
//!       0 => base + 0
//!       1 => base + 1
//!       2 => base + 2
//!       3 => ESCAPE (exact original byte stored in `escapes` side-table as `(idx_in_group, val)`)
//!
//! Guarantees exact 0-ULP bit identity across all 256 possible E8M0 bytes (0x00..=0xFF)
//! while enabling branchless AVX-512 SIMD unpack + O(n_escapes) scatter patch.

pub const MXFP4_BLOCK_SIZE: usize = 32;
pub const SCALE2B_GROUP_BLOCKS: usize = 64;

/// Exact IEEE-like OCP MXFP4 E2M1 lookup table (4-bit code -> f32).
/// Bit 3 = sign, bits 2..1 = exponent, bit 0 = mantissa.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Convert OCP E8M0 unsigned 8-bit exponent byte to exact f32 scale (`2^(e - 127)`).
/// `0xFF` represents NaN in OCP spec; `0x00` represents `2^-127`.
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0xFF {
        return f32::NAN;
    }
    if e == 0 {
        // 2^-127 is a normal subnormal-adjacent power: f32::from_bits(0x0040_0000) == 2^-127
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((e as u32) << 23)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scale2bEscape {
    pub idx_in_group: u8,
    pub exact_val: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Scale2bGroupHeader {
    pub base: u8,
    pub n_escapes: u8,
    pub escape_offset: u32,
    pub deltas: [u8; 16],
}

#[derive(Debug, Clone)]
pub struct Scale2bBuffer {
    pub num_blocks: usize,
    pub groups: Vec<Scale2bGroupHeader>,
    pub escapes: Vec<Scale2bEscape>,
}

impl Scale2bBuffer {
    /// Pack arbitrary raw E8M0 scale bytes with guaranteed 0-ULP bit-exact invertibility.
    pub fn pack(raw_scales: &[u8]) -> Self {
        let num_blocks = raw_scales.len();
        let num_groups = num_blocks.div_ceil(SCALE2B_GROUP_BLOCKS);
        let mut groups = Vec::with_capacity(num_groups);
        let mut escapes = Vec::new();

        for g in 0..num_groups {
            let start = g * SCALE2B_GROUP_BLOCKS;
            let end = (start + SCALE2B_GROUP_BLOCKS).min(num_blocks);
            let slice = &raw_scales[start..end];

            // Histogram over 0..=255 to pick optimal `base` maximizing coverage of [base, base+2]
            // without wrap-around across 255.
            let mut hist = [0u16; 256];
            for &s in slice {
                hist[s as usize] += 1;
            }
            let mut best_base: u8 = 0;
            let mut best_cov: u16 = 0;
            for b in 0u16..=253 {
                let cov = hist[b as usize] + hist[b as usize + 1] + hist[b as usize + 2];
                if cov > best_cov {
                    best_cov = cov;
                    best_base = b as u8;
                }
            }

            let escape_offset = escapes.len() as u32;
            let mut deltas = [0u8; 16];
            let mut n_escapes: u8 = 0;

            for (i, &s) in slice.iter().enumerate() {
                let code: u8 = if s >= best_base && (s - best_base) <= 2 {
                    s - best_base
                } else {
                    escapes.push(Scale2bEscape {
                        idx_in_group: i as u8,
                        exact_val: s,
                    });
                    n_escapes += 1;
                    3
                };
                deltas[i >> 2] |= code << ((i & 3) * 2);
            }

            groups.push(Scale2bGroupHeader {
                base: best_base,
                n_escapes,
                escape_offset,
                deltas,
            });
        }

        Self {
            num_blocks,
            groups,
            escapes,
        }
    }

    /// Exact 0-ULP unpack back to raw E8M0 bytes.
    pub fn unpack(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.num_blocks);
        for (g, hdr) in self.groups.iter().enumerate() {
            let start = g * SCALE2B_GROUP_BLOCKS;
            let end = (start + SCALE2B_GROUP_BLOCKS).min(self.num_blocks);
            let len = end - start;
            for i in 0..len {
                let code = (hdr.deltas[i >> 2] >> ((i & 3) * 2)) & 0x03;
                out[start + i] = hdr.base.wrapping_add(code);
            }
            let esc_start = hdr.escape_offset as usize;
            let esc_end = esc_start + hdr.n_escapes as usize;
            for esc in &self.escapes[esc_start..esc_end] {
                out[start + esc.idx_in_group as usize] = esc.exact_val;
            }
        }
    }

    /// Total serialized memory footprint in bytes (17B payload + metadata + escapes).
    pub fn compressed_bytes(&self) -> usize {
        // Compact wire format: 1B base + 1B n_escapes + 16B deltas + 2B * escapes
        self.groups.len() * 18 + self.escapes.len() * 2
    }

    pub fn raw_bytes(&self) -> usize {
        self.num_blocks
    }

    pub fn compression_ratio(&self) -> f64 {
        self.raw_bytes() as f64 / self.compressed_bytes().max(1) as f64
    }
}

/// Scalar FP64-accumulated reference GEMV for MXFP4 weights `[out_dim, in_dim]` x `x[in_dim]`.
/// Used as golden ground truth for verifying Zen 5 AVX-512 and SM120 CUDA kernels.
pub fn mxfp4_gemv_reference(
    fp4_packed: &[u8],
    scales_e8m0: &[u8],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    assert_eq!(in_dim % MXFP4_BLOCK_SIZE, 0);
    let blocks_per_row = in_dim / MXFP4_BLOCK_SIZE;
    let packed_row_bytes = in_dim / 2;
    assert_eq!(fp4_packed.len(), out_dim * packed_row_bytes);
    assert_eq!(scales_e8m0.len(), out_dim * blocks_per_row);
    assert_eq!(x.len(), in_dim);

    let mut y = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let mut acc = 0.0f64;
        let row_w = &fp4_packed[r * packed_row_bytes..(r + 1) * packed_row_bytes];
        let row_s = &scales_e8m0[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let scale = e8m0_to_f32(row_s[b]) as f64;
            let mut blk_dot = 0.0f64;
            let base_k = b * MXFP4_BLOCK_SIZE;
            let base_byte = b * (MXFP4_BLOCK_SIZE / 2);
            for j in 0..(MXFP4_BLOCK_SIZE / 2) {
                let packed = row_w[base_byte + j];
                let w0 = E2M1_LUT[(packed & 0x0F) as usize] as f64;
                let w1 = E2M1_LUT[((packed >> 4) & 0x0F) as usize] as f64;
                blk_dot += w0 * (x[base_k + 2 * j] as f64) + w1 * (x[base_k + 2 * j + 1] as f64);
            }
            acc += blk_dot * scale;
        }
        y[r] = acc as f32;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale2b_exhaustive_0ulp_all_256_values() {
        let mut raw = Vec::with_capacity(2048);
        for v in 0u8..=255 {
            raw.push(v);
        }
        // Append tight distribution with scattered 0x00 and 0xFF
        for i in 0..1792 {
            raw.push(match i % 67 {
                0 => 0x00,
                1 => 0xFF,
                _ => 123 + (i % 3) as u8,
            });
        }
        let packed = Scale2bBuffer::pack(&raw);
        let mut out = vec![0u8; raw.len()];
        packed.unpack(&mut out);
        assert_eq!(raw, out, "Scale2b must be 0-ULP bit-exact for all 256 E8M0 bytes");
    }

    #[test]
    fn e2m1_gemv_exact() {
        // 32 weights all code 0x2 (value 1.0), scale 127 (2^0 = 1.0), x all 2.0 => dot = 64.0
        let fp4 = vec![0x22u8; 16];
        let scales = vec![127u8; 1];
        let x = vec![2.0f32; 32];
        let y = mxfp4_gemv_reference(&fp4, &scales, &x, 1, 32);
        assert!((y[0] - 64.0).abs() < 1e-6);
    }
}

