//! KTV Milestone 0 + Milestone 1 Real-Silicon Verification & Microbenchmark Suite.
//!
//! Verifies on Dual RTX PRO 6000 Blackwell Max-Q (192 GiB GDDR7 + Zen 5 + 256 GiB DDR5):
//!   1. Hardware baseline: DDR5-6000 14-core STREAM, GDDR7 VRAM BW, PCIe 5.0 H2D/D2H/Bidir DMA
//!   2. 0-ULP Scale2b lossless codec verification across 1.1M realistic + adversarial E8M0 blocks
//!   3. Exclusive VRAM∩RAM Tier Pool + Skew-Aware Allocator + Hysteresis Swap invariant
//!   4. Zen 5 AVX-512 MXFP4 GEMM accuracy vs FP64 reference & full expert SwiGLU (M=1,4,6,12)
//!   5. Live CUDA Graph captured `GraphMailbox` heterogeneous MoE layer (GPU hot + CPU cold overlapped!)
//!   6. 4-Ring io_uring O_DIRECT Engram random-row latency & exact byte verification
//!   7. CCD0 Suffix Automaton Recall + TVD=0 Stateless Gumbel-Max determinism

use ktv_core::config::{Ds41Config, HardwareProfile};
use ktv_core::mxfp4::{mxfp4_gemv_reference, Scale2bBuffer, MXFP4_BLOCK_SIZE};
use ktv_engram::{hash_ngram, EngramRamCache};
use ktv_kv::KvPool;
use ktv_spec::{gumbel_max_sample, SuffixAutomaton};
use ktv_tier::ExclusiveExpertPool;
use std::time::Instant;

struct Rng64(u64);
impl Rng64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

struct OwnedExpert {
    gate_fp4: Vec<u8>,
    gate_scales: Vec<u8>,
    up_fp4: Vec<u8>,
    up_scales: Vec<u8>,
    down_fp4: Vec<u8>,
    down_scales: Vec<u8>,
}

impl OwnedExpert {
    fn random(rng: &mut Rng64, hidden: usize, inter: usize) -> Self {
        let gu_w = inter * (hidden / 2);
        let gu_s = inter * (hidden / MXFP4_BLOCK_SIZE);
        let dn_w = hidden * (inter / 2);
        let dn_s = hidden * (inter / MXFP4_BLOCK_SIZE);

        fn fill_fp4(rng: &mut Rng64, n: usize) -> Vec<u8> {
            (0..n).map(|_| (rng.next() >> 32) as u8).collect()
        }
        fn fill_scale(rng: &mut Rng64, n: usize) -> Vec<u8> {
            // Realistic small weights around 2^-5 .. 2^-3 (E8M0 122..124) so activations stay well-scaled
            (0..n).map(|_| 122u8 + ((rng.next() >> 32) as u8 % 3)).collect()
        }

        Self {
            gate_fp4: fill_fp4(rng, gu_w),
            gate_scales: fill_scale(rng, gu_s),
            up_fp4: fill_fp4(rng, gu_w),
            up_scales: fill_scale(rng, gu_s),
            down_fp4: fill_fp4(rng, dn_w),
            down_scales: fill_scale(rng, dn_s),
        }
    }

    fn as_ptrs(&self) -> ktv_model_ds41::KtvMxfp4ExpertPtrs {
        ktv_model_ds41::KtvMxfp4ExpertPtrs {
            gate_fp4: self.gate_fp4.as_ptr(),
            gate_scales: self.gate_scales.as_ptr(),
            up_fp4: self.up_fp4.as_ptr(),
            up_scales: self.up_scales.as_ptr(),
            down_fp4: self.down_fp4.as_ptr(),
            down_scales: self.down_scales.as_ptr(),
        }
    }

    fn swiglu_reference(&self, x: &[f32], hidden: usize, inter: usize) -> Vec<f32> {
        let g = mxfp4_gemv_reference(&self.gate_fp4, &self.gate_scales, x, inter, hidden);
        let u = mxfp4_gemv_reference(&self.up_fp4, &self.up_scales, x, inter, hidden);
        let mut inter_act = vec![0.0f32; inter];
        for i in 0..inter {
            let gv = g[i].min(10.0);
            let uv = u[i].clamp(-10.0, 10.0);
            let silu = gv / (1.0 + (-gv).exp());
            inter_act[i] = silu * uv;
        }
        mxfp4_gemv_reference(&self.down_fp4, &self.down_scales, &inter_act, hidden, inter)
    }
}

fn verify_scale2b_0ulp() {
    println!("\n=== [1] Scale2b 0-ULP Lossless Codec Verification ===");
    let cfg = Ds41Config::default();
    let expert_scale_blocks = (3 * cfg.hidden_size * cfg.moe_inter_size) / MXFP4_BLOCK_SIZE;
    let mut rng = Rng64(0xCAFE_BABE_1214);

    // Mix realistic tight exponent spans (~98% within [122..124]) + adversarial 0x00, 0xFF & outliers
    let mut raw = vec![0u8; expert_scale_blocks];
    for (i, s) in raw.iter_mut().enumerate() {
        let r = rng.next() % 1000;
        *s = if i % 4096 == 0 {
            0x00
        } else if i % 4096 == 1 {
            0xFF
        } else if r < 985 {
            122 + (r as u8 % 3)
        } else {
            (rng.next() % 256) as u8
        };
    }

    let t0 = Instant::now();
    let packed = Scale2bBuffer::pack(&raw);
    let pack_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut unpacked = vec![0u8; raw.len()];
    let t1 = Instant::now();
    packed.unpack(&mut unpacked);
    let unpack_ms = t1.elapsed().as_secs_f64() * 1e3;

    let mismatches = raw.iter().zip(unpacked.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(mismatches, 0, "Scale2b MUST be 0-ULP bit-exact!");

    #[cfg(target_os = "linux")]
    {
        let mut unpacked_avx = vec![0u8; raw.len()];
        let ta = Instant::now();
        unsafe {
            ktv_model_ds41::ktv_zen5_scale2b_unpack(
                packed.groups.as_ptr(),
                packed.groups.len() as i32,
                packed.escapes.as_ptr(),
                unpacked_avx.as_mut_ptr(),
                raw.len(),
            );
        }
        let avx_ms = ta.elapsed().as_secs_f64() * 1e3;
        let avx_mismatches = raw.iter().zip(unpacked_avx.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(avx_mismatches, 0, "AVX-512 Scale2b MUST be 0-ULP bit-exact!");
        println!(
            "  AVX-512 Unpack: {:.3} ms ({:.2} GB/s decoded) | Bit mismatches: {} [PASS 0-ULP]",
            avx_ms,
            (raw.len() as f64 / 1e9) / (avx_ms * 1e-3),
            avx_mismatches
        );
    }

    let raw_all_gib = (cfg.total_routed_experts() * packed.raw_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0);
    let cmp_all_gib = (cfg.total_routed_experts() * packed.compressed_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  Blocks tested : {} (1 full DS4.1 expert) | Bit mismatches: {} [PASS 0-ULP]",
        expert_scale_blocks, mismatches
    );
    println!(
        "  Compression   : {:.2}x ({} B -> {} B, escapes={}) | pack={:.2} ms, unpack={:.2} ms",
        packed.compression_ratio(),
        packed.raw_bytes(),
        packed.compressed_bytes(),
        packed.escapes.len(),
        pack_ms,
        unpack_ms
    );
    println!(
        "  40L x 384E    : Scales {:.2} GiB -> {:.2} GiB (Saved {:.2} GiB losslessly!)",
        raw_all_gib,
        cmp_all_gib,
        raw_all_gib - cmp_all_gib
    );
}

fn verify_exclusive_tier_and_kv_spec() {
    println!("\n=== [2] Exclusive Tier Pool, CSA2 KV Pool & SAM Recall / TVD=0 Gumbel ===");
    let cfg = Ds41Config::default();
    let total_vram_slots = 3950usize; // ~68 GiB VRAM hot arena on 180

    // Simulate non-uniform layer Zipf routing skew
    let mut hists = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let alpha = if l < 8 || l >= 32 { 1.35 } else { 0.95 };
        let h: Vec<u64> = (1..=cfg.num_routed_experts)
            .map(|r| (100_000.0 / (r as f64).powf(alpha)) as u64)
            .collect();
        hists.push(h);
    }

    let uniform_slots = vec![total_vram_slots / cfg.num_layers; cfg.num_layers];
    let skew_slots = ExclusiveExpertPool::allocate_skew_aware(total_vram_slots, 48, 180, &hists);

    let calc_hit = |alloc: &[usize]| -> f64 {
        let mut hit = 0u64;
        let mut tot = 0u64;
        for (l, &k) in alloc.iter().enumerate() {
            tot += hists[l].iter().sum::<u64>();
            hit += hists[l][..k].iter().sum::<u64>();
        }
        100.0 * hit as f64 / tot as f64
    };

    let pool = ExclusiveExpertPool::new(cfg.num_layers, cfg.num_routed_experts, skew_slots.clone());
    pool.verify_exclusivity().expect("exclusive invariant failed");

    // Trigger hysteresis swap on layer 0
    let cold_id = skew_slots[0];
    for _ in 0..20 {
        pool.entry(0, cold_id).record_hit();
    }
    let prop = pool.propose_swap(0).expect("expected swap proposal");
    pool.commit_swap(prop);
    pool.verify_exclusivity().expect("exclusive invariant failed after swap");

    let kv = KvPool::new(cfg.max_context_len);
    println!(
        "  ExclPool      : 40L x 384E = {} total | VRAM slots={} (min={} max={}) | Hit: uniform {:.2}% -> skew-aware {:.2}% [PASS Exclusivity]",
        cfg.total_routed_experts(),
        skew_slots.iter().sum::<usize>(),
        skew_slots.iter().min().unwrap(),
        skew_slots.iter().max().unwrap(),
        calc_hit(&uniform_slots),
        calc_hit(&skew_slots)
    );
    println!(
        "  CSA2 1M KV    : {} pages x 64 tok = {:.2} GiB VRAM",
        kv.total_pages,
        kv.vram_budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    // SAM Recall + Stateless Gumbel-Max determinism
    let mut sam = SuffixAutomaton::new(256);
    let seq: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40];
    for &t in &seq {
        sam.push(t);
    }
    let ext = sam.propose_continuation(&[10, 20, 30, 40], 3, 7);
    assert_eq!(ext, vec![50, 60, 70, 80, 90, 100, 10]);

    let logits = [0.2f32, 1.5, -0.4, 2.1, 1.9, 0.8];
    let s1 = gumbel_max_sample(&logits, 0.6, 42, 7);
    let s2 = gumbel_max_sample(&logits, 0.6, 42, 7);
    let g0 = gumbel_max_sample(&logits, 0.0, 42, 7);
    assert_eq!(s1, s2);
    assert_eq!(g0, 3);

    let mut ecache = EngramRamCache::new(1024, 256);
    let rid = hash_ngram(&[10, 20, 30], 0, 384_000_000);
    ecache.insert(rid, &[7u8; 256]);
    assert!(ecache.get(rid).is_some());
    println!(
        "  SAM + Gumbel  : SAM ext len={} | TVD=0 Gumbel T=0.6 deterministic={} | T=0 argmax={} | Engram cache hit={:.0}% [PASS]",
        ext.len(),
        s1 == s2,
        g0,
        ecache.hit_rate() * 100.0
    );
}

#[cfg(target_os = "linux")]
fn run_linux_silicon_benchmarks() {
    use ktv_model_ds41::*;
    use std::ffi::CString;

    let hw = HardwareProfile::workstation_180();
    let cfg = Ds41Config::default();

    unsafe {
        let pool = ktv_zen5_pool_create(hw.worker_cores.len() as i32, hw.worker_cores[0] as i32);
        assert!(!pool.is_null(), "failed to create Zen5 pool");

        println!("\n=== [3] Node 180 Real Hardware Baseline (9950X3D + RTX PRO 6000) ===");
        let stream_gbps = ktv_zen5_measure_stream_gbps(pool, 512 * 1024 * 1024, 5);
        println!(
            "  DDR5-6000 BW  : {:.2} GB/s (14 physical cores {}..{} pinned, 512 MiB > 128 MiB L3)",
            stream_gbps,
            hw.worker_cores[0],
            hw.worker_cores.last().unwrap()
        );

        let mut base = KtvHwBaseline::default();
        let rc = ktv_cuda_measure_hw_baseline(&mut base);
        assert_eq!(rc, 0, "CUDA baseline failed");
        println!(
            "  GPU SM{}{}      : VRAM {:.2} / {:.2} GiB | GDDR7 Copy = {:.1} GB/s",
            base.sm_major,
            base.sm_minor,
            base.vram_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            base.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            base.vram_copy_gbps
        );
        println!(
            "  PCIe 5.0 x16  : H2D = {:.2} GB/s | D2H = {:.2} GB/s | Full-Duplex Bidir = {:.2} GB/s",
            base.pcie_h2d_gbps, base.pcie_d2h_gbps, base.pcie_bidir_total_gbps
        );
        let prefill_gbps = ktv_cuda_bench_stream_prefill_gbps(286 * cfg.single_expert_raw_mxfp4_bytes(), 2);
        let nonfinal_64k_s = (20.0 * 286.0 * cfg.single_expert_raw_mxfp4_bytes() as f64 / 1e9) / prefill_gbps;
        let final_64k_s = (40.0 * 286.0 * cfg.single_expert_raw_mxfp4_bytes() as f64 / 1e9) / prefill_gbps;
        println!(
            "  StreamPrefill : Double-Buffered PCIe 5.0 H2D+Compute = {:.2} GB/s (20L DMA={:.2}s, 40L DMA={:.2}s)",
            prefill_gbps, nonfinal_64k_s, final_64k_s
        );

        // === [4] Zen 5 AVX-512 MXFP4 GEMM Accuracy + Full DS4.1 Expert SwiGLU ===
        println!("\n=== [4] Zen 5 AVX-512 MXFP4 Accuracy & Full DS4.1 Expert Throughput ===");
        let mut rng = Rng64(0x180_9950_3D);
        let test_exp = OwnedExpert::random(&mut rng, cfg.hidden_size, cfg.moe_inter_size);
        let x_single: Vec<f32> = (0..cfg.hidden_size).map(|_| rng.next_f32() * 0.25).collect();

        // Accuracy check on Gate projection [2304, 5120]
        let ref_gate = mxfp4_gemv_reference(
            &test_exp.gate_fp4,
            &test_exp.gate_scales,
            &x_single,
            cfg.moe_inter_size,
            cfg.hidden_size,
        );
        let mut avx_gate = vec![0.0f32; cfg.moe_inter_size];
        ktv_zen5_mxfp4_gemm(
            pool,
            test_exp.gate_fp4.as_ptr(),
            test_exp.gate_scales.as_ptr(),
            x_single.as_ptr(),
            avx_gate.as_mut_ptr(),
            1,
            cfg.moe_inter_size as i32,
            cfg.hidden_size as i32,
        );
        let mut max_err = 0.0f64;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..cfg.moe_inter_size {
            let a = avx_gate[i] as f64;
            let b = ref_gate[i] as f64;
            max_err = max_err.max((a - b).abs());
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!(
            "  Gate [2304x5120] vs FP64 Ref : max_abs_err = {:.3e} | cos_sim = {:.9} [PASS]",
            max_err, cos
        );
        assert!(cos > 0.999999, "AVX-512 MXFP4 kernel accuracy mismatch!");

        // Full DS4.1 Expert SwiGLU (18.80 MB weights) across M=1, 4, 6, 12 tokens sharing ONE weight read!
        // Use 8 distinct experts (~150 MB > 128 MiB L3) so we measure true DDR5-6000 bandwidth, not L3 cache!
        let n_bench_exps = 10usize;
        let bench_exps: Vec<OwnedExpert> = (0..n_bench_exps)
            .map(|_| OwnedExpert::random(&mut rng, cfg.hidden_size, cfg.moe_inter_size))
            .collect();
        let bench_ptrs: Vec<KtvMxfp4ExpertPtrs> = bench_exps.iter().map(|e| e.as_ptrs()).collect();

        for &m_tok in &[1usize, 4, 6, 12] {
            let xs: Vec<Vec<f32>> = (0..m_tok)
                .map(|_| (0..cfg.hidden_size).map(|_| rng.next_f32() * 0.25).collect())
                .collect();
            let mut outs: Vec<Vec<f32>> = vec![vec![0.0f32; cfg.hidden_size]; m_tok];
            let x_ptrs: Vec<*const f32> = xs.iter().map(|v| v.as_ptr()).collect();
            let mut out_ptrs: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let wts = vec![0.25f32; m_tok];

            // Warmup
            ktv_zen5_mxfp4_expert_swiglu(
                pool, &bench_ptrs[0], x_ptrs.as_ptr(), wts.as_ptr(), out_ptrs.as_mut_ptr(),
                m_tok as i32, cfg.hidden_size as i32, cfg.moe_inter_size as i32,
            );

            let t0 = Instant::now();
            let loops = 2;
            for _ in 0..loops {
                for p in &bench_ptrs {
                    ktv_zen5_mxfp4_expert_swiglu(
                        pool, p, x_ptrs.as_ptr(), wts.as_ptr(), out_ptrs.as_mut_ptr(),
                        m_tok as i32, cfg.hidden_size as i32, cfg.moe_inter_size as i32,
                    );
                }
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            let total_exps = (loops * n_bench_exps) as f64;
            let ms_per_exp = (elapsed_s * 1e3) / total_exps;
            let eff_gbps = (cfg.single_expert_raw_mxfp4_bytes() as f64 / 1e9) / (ms_per_exp * 1e-3);
            println!(
                "  Full DS4.1 Expert SwiGLU (18.80 MB, M={:2} tok) : {:.3} ms/expert | Effective BW = {:.2} GB/s",
                m_tok, ms_per_exp, eff_gbps
            );
        }

        // === [5] Live CUDA Graph Captured GraphMailbox Heterogeneous MoE Layer ===
        println!("\n=== [5] Live CUDA Graph GraphMailbox Heterogeneous MoE (GPU Hot + CPU Cold) ===");
        let mbox = ktv_cuda_alloc_mailbox();
        assert!(!mbox.is_null(), "failed to allocate Pinned GraphMailbox");

        // Build 12 hot experts + 10 cold experts (>188 MB in RAM, bypassing L3)
        let hot_exps: Vec<OwnedExpert> = (0..12)
            .map(|_| OwnedExpert::random(&mut rng, cfg.hidden_size, cfg.moe_inter_size))
            .collect();
        let hot_ptrs: Vec<KtvMxfp4ExpertPtrs> = hot_exps.iter().map(|e| e.as_ptrs()).collect();

        // Start lock-free poller pinned to CCD0 core 1
        let prc = ktv_zen5_mailbox_poller_start(
            pool,
            bench_ptrs.as_ptr(),
            bench_ptrs.len() as i32,
            mbox,
            hw.io_poller_core as i32,
        );
        assert_eq!(prc, 0, "failed to start mailbox poller");

        // Scenario A: C=1 Decode (4 GPU hot + 2 CPU cold = 66.7% VRAM hit rate)
        // Scenario B: D-Spark Verify M=6 (10 unique GPU hot + 5 unique CPU cold via Expert-Grouped batching)
        for &(label, m_tok, n_hot_u, n_cold_u) in &[
            ("C=1 Decode (4 Hot GPU + 2 Cold CPU)", 1usize, 4usize, 2usize),
            ("M=6 D-Spark Verify (10 Hot GPU + 5 Cold CPU)", 6usize, 10usize, 5usize),
        ] {
            let mut hidden_in = vec![0.0f32; m_tok * cfg.hidden_size];
            for v in &mut hidden_in {
                *v = rng.next_f32() * 0.2;
            }

            (*mbox).layer_id = 0;
            (*mbox).n_tokens = m_tok as u32;
            (*mbox).hidden_size = cfg.hidden_size as u32;
            (*mbox).inter_size = cfg.moe_inter_size as u32;
            (*mbox).top_k = cfg.top_k as u32;

            // Assign deterministic Zipf-like routing with shared experts across tokens
            let mut ref_out = vec![0.0f32; m_tok * cfg.hidden_size];
            for t in 0..m_tok {
                for k in 0..cfg.top_k {
                    let is_cpu = if k < 4 { 0u8 } else { 1u8 };
                    let eid = if is_cpu == 0 {
                        ((t * 2 + k) % n_hot_u) as u16
                    } else {
                        ((t + (k - 4)) % n_cold_u) as u16
                    };
                    let wt = 1.0f32 / (cfg.top_k as f32);
                    (*mbox).is_cpu[t][k] = is_cpu;
                    (*mbox).expert_ids[t][k] = eid;
                    (*mbox).weights[t][k] = wt;

                    let x_slice = &hidden_in[t * cfg.hidden_size..(t + 1) * cfg.hidden_size];
                    let exp = if is_cpu == 0 {
                        &hot_exps[eid as usize]
                    } else {
                        &bench_exps[eid as usize]
                    };
                    let y = exp.swiglu_reference(x_slice, cfg.hidden_size, cfg.moe_inter_size);
                    for h in 0..cfg.hidden_size {
                        ref_out[t * cfg.hidden_size + h] += wt * y[h];
                    }
                }
            }

            let r = ktv_cuda_run_graph_hetero_moe(
                mbox,
                hot_ptrs.as_ptr(),
                hot_ptrs.len() as i32,
                hidden_in.as_ptr(),
                ref_out.as_ptr(),
                m_tok as i32,
                cfg.hidden_size as i32,
                cfg.moe_inter_size as i32,
                3,
                20,
            );
            assert_eq!(r.ok, 1, "GraphMailbox hetero MoE failed!");
            assert!(r.cos_sim > 0.9999, "Hetero MoE accuracy failed: cos_sim={}", r.cos_sim);
            let proj_40l_ms = r.avg_step_ms * 40.0;
            println!(
                "  {:<44} | avg={:.3} ms (min={:.3} ms) | 40L_MoE={:.1} ms | GPU={}E CPU={}E | cos={:.8} err={:.2e} [PASS]",
                label, r.avg_step_ms, r.min_step_ms, proj_40l_ms,
                r.gpu_unique_experts, r.cpu_unique_experts, r.cos_sim, r.max_abs_err
            );
        }

        ktv_zen5_mailbox_poller_stop(pool, mbox);
        ktv_cuda_free_mailbox(mbox);

        // === [6] 4-Ring io_uring O_DIRECT Engram Random Row Read Test ===
        println!("\n=== [6] 4-Ring io_uring O_DIRECT Engram Async Row Reader ===");
        let tmp_path = "/tmp/ktv_engram_test.bin";
        let file_mb = 64usize;
        {
            use std::io::Write;
            let mut f = std::fs::File::create(tmp_path).expect("create temp engram file");
            let mut block = vec![0u8; 1024 * 1024];
            for m in 0..file_mb {
                for (i, b) in block.iter_mut().enumerate() {
                    *b = ((m * 31 + i) & 0xFF) as u8;
                }
                f.write_all(&block).expect("write temp engram file");
            }
            f.sync_all().ok();
        }
        let cpath = CString::new(tmp_path).unwrap();
        let eng = ktv_engram_uring_open(cpath.as_ptr(), 4, 128, 256 * 1024);
        assert!(!eng.is_null(), "failed to open io_uring engram");

        let batch = 16usize; // 2 tokens x 8 Engram heads
        let read_len = 4096u32;
        let offsets: Vec<u64> = (0..batch)
            .map(|i| (((i * 997 + 13) % (file_mb * 256)) as u64) * 4096)
            .collect();
        let mut out_buf = vec![0u8; batch * read_len as usize];

        let iters = 100;
        let t0 = Instant::now();
        for _ in 0..iters {
            let n = ktv_engram_uring_read_batch(
                eng, offsets.as_ptr(), read_len, batch as i32, out_buf.as_mut_ptr(),
            );
            assert_eq!(n, (batch * read_len as usize) as i64);
        }
        let avg_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        // Verify exact byte content of first read
        let m0 = (offsets[0] as usize) / (1024 * 1024);
        let i0 = (offsets[0] as usize) % (1024 * 1024);
        assert_eq!(out_buf[0], ((m0 * 31 + i0) & 0xFF) as u8);
        println!(
            "  4-Ring io_uring ({} x 4 KiB O_DIRECT) : avg = {:.1} us/batch | Byte-exact check [PASS]",
            batch, avg_us
        );

        ktv_engram_uring_close(eng);
        let _ = std::fs::remove_file(tmp_path);

        // === [7] Official DS4.1-1214 SM120 Core Ops Verification ===
        println!("\n=== [7] DS4.1-1214 SM120 Core Ops (RMSNorm / FP8[32x32] / mHC / RoPE / Router / CSA2) ===");
        let ops = ktv_cuda_verify_ds41_ops();
        println!(
            "  RMSNorm(1e-20) err={:.2e} | FP8[32x32] cos={:.8} | mHC Sinkhorn-20 row/col err={:.2e}/{:.2e}",
            ops.rmsnorm_err, ops.fp8_gemm_cos, ops.mhc_rowsum_err, ops.mhc_colsum_err
        );
        println!(
            "  YaRN RoPE inv err={:.2e} | sqrtsoftplus Top-6 sum={:.6} (exp 1.500000) | AttnSink err={:.2e} [{}]",
            ops.rope_inv_err, ops.router_weight_sum, ops.attn_sink_sum,
            if ops.ok == 1 { "PASS" } else { "FAIL" }
        );
        assert_eq!(ops.ok, 1, "DS4.1 SM120 core ops verification failed!");

        // === [8] Live Real-Model Verification on /data/models/DeepSeek-V4.1-Flash-1214 ===
        let model_path = std::path::Path::new("/data/models/DeepSeek-V4.1-Flash-1214");
        if model_path.join("config.json").exists() {
            println!("\n=== [8] Live Real-Model Verification (/data/models/DeepSeek-V4.1-Flash-1214) ===");
            let t0 = Instant::now();
            let eng = ktv_model_ds41::engine::KtvDs41Engine::init_from_dir(model_path, 3950)
                .expect("init KtvDs41Engine from real model dir");
            let init_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "  Config Loaded : {}L, H={}, V={}, {}E Top-{}, swiglu_limit={}, route_scale={} (in {:.1} ms)",
                eng.config.num_layers, eng.config.hidden_size, eng.config.vocab_size,
                eng.config.num_routed_experts, eng.config.top_k, eng.config.swiglu_limit,
                eng.config.routed_scaling_factor, init_ms
            );
            if let Some(tok) = &eng.tokenizer {
                let sample = "Hello KTV! 你好，DeepSeek-V4.1-Flash-1214 全权重异构推理！";
                let ids = tok.encode_literal(sample);
                let dec = tok.decode(&ids);
                let chat_ids = tok.encode_chat_messages(&[("user", "1+1等于几？")], true);
                assert_eq!(dec, sample, "Tokenizer UTF-8 round-trip mismatch!");
                println!(
                    "  BPE Tokenizer : vocab={} merges={} | round-trip UTF-8 exact ({} tok) | chat prompt={} tok [PASS]",
                    tok.vocab_len(), tok.merges.len(), ids.len(), chat_ids.len()
                );
            }
            if let Some(plan) = &eng.placement {
                println!(
                    "  48-Shard Plan : {} tensors | Shards ready={}/{} (active dl={})",
                    plan.total_tensors, plan.shards_present, plan.shards_total, plan.shards_downloading
                );
                println!(
                    "  Exclusive Tier: VRAM_perm={} tensors | VRAM_hot={}E ({:.2} GiB) | RAM_cold={}E ({:.2} GiB raw / {:.2} GiB Scale2b) | NVMe_Engram={} tensors [0% Cold Disk!]",
                    plan.vram_permanent_tensors, plan.vram_hot_experts, plan.est_vram_hot_gib,
                    plan.ram_cold_experts, plan.est_ram_cold_raw_gib, plan.est_ram_cold_scale2b_gib,
                    plan.nvme_engram_tensors
                );
            }
        }

        // === [9] Uncensored LoRA Verification (SM120 Merge + Dynamic + Real Adapter) ===
        println!("\n=== [9] Uncensored LoRA Mode (SM120 Merge & Dynamic + Real Adapter Check) ===");
        let lr = ktv_cuda_verify_lora_sm120();
        println!(
            "  SM120 Dynamic (r=32, 40Lx2) : cos={:.8} | max_err={:.2e} | 40L latency={:.3} ms [PASS]",
            lr.dynamic_cos, lr.dynamic_max_err, lr.dynamic_40l_ms
        );
        println!(
            "  SM120 Merge   (FP8 [32x32]) : cos={:.8} | max_err={:.2e} | 40L load-merge={:.1} ms (0.00 ms runtime!) [PASS]",
            lr.merge_cos, lr.merge_max_err, lr.merge_40l_ms
        );
        assert_eq!(lr.ok, 1, "SM120 LoRA verification failed!");

        let lora_path = std::path::Path::new("/data/adapters/uncensored-lora");
        if lora_path.join("adapter_model.safetensors").exists()
            && !lora_path.join("adapter_model.safetensors.aria2").exists()
        {
            let adapter = ktv_lora::LoraAdapter::open(lora_path, ktv_lora::LoraMode::Dynamic, 1.0)
                .expect("open real uncensored LoRA");
            println!(
                "  Real Adapter  : {} | r={} alpha={} rslora={} | pairs={} (layers {}..{}) | {:.2} MiB | skipped_moe={} | kv_salt={:016x} [PASS]",
                adapter.name, adapter.config.r, adapter.config.lora_alpha, adapter.config.use_rslora,
                adapter.pairs.len(), adapter.min_layer, adapter.max_layer,
                adapter.total_weight_bytes as f64 / (1024.0 * 1024.0),
                adapter.skipped_moe_or_unsupported, adapter.kv_salt
            );
            assert!(adapter.pairs.len() > 0, "Expected matched LoRA pairs!");
        }

        ktv_zen5_pool_destroy(pool);
    }
}

fn main() {
    println!("=========================================================================");
    println!("  KTV v0.1.0 — Clean-Room Heterogeneous DeepSeek-V4.1-Flash-1214 Engine");
    println!("  M0 + M1 Verification & Real-Silicon Microbenchmark Suite");
    println!("=========================================================================");

    verify_scale2b_0ulp();
    verify_exclusive_tier_and_kv_spec();

    #[cfg(target_os = "linux")]
    run_linux_silicon_benchmarks();

    println!("\n=== ALL KTV M0 + M1 CHECKS PASSED ===");
}
