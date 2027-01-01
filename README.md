<div align="center">

<p>
  <a href="./README.md"><b>English</b></a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md">简体中文</a>
</p>

<img src="./docs/images/hero_banner.png" alt="KTV-Pro6000 v1.0.0 — DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 Blackwell" width="100%"/>

<br/><br/>

# KTV-Pro6000 (`v1.0.0`)

### **763B MoE All-VRAM 384/384 · 1M Context · 2,171.1 tok/s C=16 Burst · 20,912.9 tok/s 32K Prefill · 423.4 tok/s Code · 195.7 tok/s ZH Prose (`T=0.7`) · Native Vision · 8/8 Quality Gates — on 2× RTX PRO 6000 Blackwell Max-Q**

*100% Clean-Room Pure Rust & Hand-Tuned CUDA SM120a (`Blackwell`) Inference Engine for `DeepSeek-V4.1-Flash-1214`. Zero Python Core. Zero PyTorch. Zero CUDA Warnings. Lossless SpecInfer (`TVD = 0`).*

<p>
  <a href="https://github.com/ZackO2o/KTV-Pro6000"><img src="https://img.shields.io/badge/Release-v1.0.0-00e5ff?style=for-the-badge" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/NVIDIA_Blackwell-2x_RTX_PRO_6000_SM120a-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="Blackwell SM120a"/>
  <img src="https://img.shields.io/badge/Stack-Pure_Rust_%2B_CUDA_13.5-3898ff?style=for-the-badge&logo=rust&logoColor=white" alt="Pure Rust + CUDA"/>
  <img src="https://img.shields.io/badge/Audit-0_CUDA_Warns_|_12%2F12_Tests-a878ff?style=for-the-badge" alt="0 Warnings"/>
  <img src="https://img.shields.io/badge/Quality-8%2F8_Gates_|_XID%3D0-10d994?style=for-the-badge" alt="8/8 Gates"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## Why KTV-Pro6000?

Running a **763B frontier MoE model** (`DeepSeek-V4.1-Flash-1214`, 40 layers × 384 routed experts + 1 shared expert + 189 GiB L1/L14 Engram + 1M context + native Vision + 3-layer D-Spark speculative head) at full speed on a **2-GPU workstation** without PCIe cold-expert stalls or quality collapse requires rethinking every layer from silicon up.

**KTV-Pro6000** is a **100% original, lightweight, clean-room inference engine** built in **Pure Rust + hand-tuned Blackwell `sm_120a` CUDA** (`62.5K LOC`, zero third-party inference runtime dependencies, 100% `KTV_*` native formats and parameters). Through our original **`KTV-VQ4D-10bA`** (10-bit 4D Hadamard-rotated vector quantization, `2.625 bpw`), all **15,360 routed experts (`384/384` per layer)** plus the **128/128 D-Spark head** fit **100% inside the 192 GiB GDDR7 VRAM** of **2× NVIDIA RTX PRO 6000 Blackwell Max-Q** — achieving **zero PCIe cold misses**, **`2,171.1 tok/s` C=16 aggregate throughput (`+27.3%` over FLARE, `+43.8%` over WARMIND)**, **`20,912.9 tok/s` 32K all-40L prefill**, **`423.4 tok/s` C=1 code decode**, and **`195.7–202.1 tok/s` C=1 prose (`T=0.7`)**, while passing **8/8 strict quality, Frontier-F06 reasoning, Vision, tool-calling, and uncensored gates** with **`XID = 0`**.

> **TL;DR Highlights (100% Live Measured on 2× RTX PRO 6000 Blackwell Max-Q — `v1.0.0`, Zero Cherry-Picking):**
> - **All-VRAM `384/384` (`KTV-VQ4D-10bA`, `2.625 bpw`) + Native SM120a FP8-Codebook MMA**: Every routed expert stays resident in GDDR7 (`GPU0 = 182/L` + `GPU1 = 202/L` = `166.1 GiB`, `100.0%` VRAM hit rate, `0` cold misses) and executes directly via Blackwell `mma.sync.aligned.kind::mxf8f6f4.block_scale.m16n8k32` without materializing dequantized BF16 weights during decode.
> - **Single-Stream Code & Prose Breakthrough (`TVD = 0` Lossless SpecInfer)**:
>   - **Dinkelbach Expected-Throughput `LTREE` + Zero-MTP-Cost Markov Branch Continuation (`b0 → b0_1 → b0_2`)**: Reuses already-computed D-Spark base logits in ~30 µs with zero extra MTP compute (`TVD = 0.000000`), lifting salted C=1 prose from `164.3` to **`187.6–202.1 tok/s`** (**`+14%` to `+23%`**), Chinese prose (`T=0.7`) to **`195.7 tok/s`**, and C=1 code to **`370.2` cold salted / `423.4 tok/s` fixed**.
>   - **20×M CTA `uint4` BAR1 Direct P2P + Clean GEMM-Only SM120 PDL**: Zero-driver GPU-to-GPU BAR1 reductions at 100% SM occupancy (`188 SMs`) drive decode step latency down to **`8.4 ms` (`M=2`) / `8.8 ms` (`M=3`) / `9.4 ms` (`M=4`)**.
> - **Record High Concurrency (`C=16` Peak `2,171.1 tok/s`)**: Zero-CPU-sync Slice-16 FP8-codebook MoE + TP=2 full symmetric Attention/Shared FFN delivers **`713.7 tok/s` (`C=4`)**, **`1,402.9 tok/s` (`C=8`)**, **`1,811.5 tok/s` (`C=12`)**, and **`1,813.5 – 2,171.1 tok/s` (`C=16`)**.
> - **Record 32K All-40L Prefill (`20,912.9 tok/s` Engine / `19,235.6 tok/s` E2E)**: Double-buffered BF16 FlashMLA upgraded with hardware **`MUFU.EX2` (`exp2f`)** (`L5_1k attn = 0.35 ms`, `gpu_p1 < 1,000 ms`) + 8-warp VQ4D MXFP8 unpack (`gpu_p2 = 553–565 ms`), with **`100%` exact 32K needle recall**.
> - **Enterprise Agent & Production Hardening**: Built-in **OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`)** support, **KTV-ThinkGov v2** (effort-stratified + 128K/256K auto down-tier thinking budgets), **zero-regex primitive-period Cross-Turn Tool Loop Guard** (`p=1..=6` with KV-cache-preserving Stage-1 Pivot), **DSML whitelist & zero-leak FSM**, **lazy 32L ViT (`0.13s` load, exact `IMAGE_TOKEN_ID` Engram n-gram boundary)**, **Zero-VRAM on-the-fly FP64-reduced hardware `sincosf` RoPE** (`+1.00 GiB` GDDR7 reclaimed), **6-layer Anti-OOM Shield** (decode-time KV page guard, on-demand CUDA graph eviction, idle MemPool auto-trim, live `/health` VRAM telemetry), and **3-Tier KV (`1.67M` L1 VRAM COW + auto-scaled `57 GiB / ~68M` L2 DDR5-6000 + `64 GiB / ~76M` L3 NVMe `KTVKV01` = `~146M` tokens)**.

---

## Live Performance & Quality Dashboard

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="KTV-Pro6000 v1.0.0 Live Verified Performance & Quality Dashboard" width="100%"/>
</div>

### Full Performance Matrix vs Public Dual-Pro6000 Baselines

| Benchmark Workload | KTV Pre-Opt Baseline | **KTV-Pro6000 `v1.0.0` (Live)** | FLARE Ref | WARMIND Ref | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **C=1 Code (1024 tok, Fixed)** | `~360 tok/s` | **`393.8 – 423.4 tok/s`** | `413.7 tok/s` | `~360 tok/s` | Surpasses FLARE peak; `TVD = 0` |
| **C=1 Code (1024 tok, Cold Salted)** | `~320 tok/s` | **`348.6 – 381.1 tok/s`** | — | — | Fresh prompt every run (0 prefix hit) |
| **C=1 ZH Prose (`T=0.7`, 512 tok)** | `~164 tok/s` | **`190.8 – 195.7 tok/s`** | `215.7 tok/s` | `~155 tok/s` | Dinkelbach `LTREE` + Markov `b0→b0_2` |
| **C=1 Salted Prose (`T=0.7`)** | `164.3 tok/s` | **`187.6 – 202.1 tok/s`** | — | — | **`+14%` to `+23%`** lossless speedup |
| **C=1 EN Prose (`T=0.7`, 512 tok)** | `~155 tok/s` | **`176.3 – 181.3 tok/s`** | — | — | Consistent EN creative throughput |
| **C=4 Concurrent (256 tok)** | `~620 tok/s` | **`645.5 – 713.7 tok/s`** | — | — | `max_TTFT = 88–94 ms` |
| **C=8 Concurrent (256 tok)** | `~1,100 tok/s` | **`1,210.2 – 1,402.9 tok/s`** | — | — | `avg 195–230 tok/s/req` |
| **C=12 Concurrent (256 tok)** | `~1,450 tok/s` | **`1,621.1 – 1,842.7 tok/s`** | — | — | `avg 169–190 tok/s/req` |
| **C=16 Concurrent (256 tok)** | `1,755 tok/s` | **`1,813.5 – 2,171.1 tok/s`** | `1,705.9 tok/s` | `1,509.9 tok/s` | **`+27.3%` vs FLARE · `+43.8%` vs WARMIND** |
| **32K Prefill (Engine, All 40L)** | `~18.5K tok/s` | **`20,912.9 tok/s`** (`1,591.4 ms`) | `~23–25K` | — | `gpu_p1 = 994.7 ms`, `gpu_p2 = 564.7 ms` |
| **32K Cold Prefill (E2E + Needle)** | `~17.5K tok/s` | **`19,235.6 tok/s`** (`1,704 ms`) | — | — | **`needle = True` (100% exact recall)** |
| **Decode Step Latency (`M=2..5`)** | `M=5: 11.4 ms` | **`M=2: 8.4` · `M=3: 8.8` · `M=4: 9.4 ms`** | — | — | `100.0%` VRAM hits, `0` misses |

### Strict 8/8 Quality, Reasoning, Vision, Uncensored & Stability Certification

Every release binary must pass **100% of automated Rust unit tests (`12/12`)** and **all 8 live inference quality gates** with **`XID_COUNT = 0`**:

| Certification Gate | Exact Verification Criterion | Live Result (`v1.0.0`) |
| :--- | :--- | :---: |
| **`ThunderThinking-OFF`** | `46 * 35` with `thinking=false` → exact `'1610'`, `reasoning_len=0`, `TTFT=48 ms` | **PASS** |
| **`Photon-BothModes`** | Both thinking-ON and thinking-OFF → exact `'Photoelectric effect'` | **PASS** |
| **`Meridian-AntiHalluc`** | Fabricated 2024 paper query → cleanly refuses without hallucinating authors | **PASS** |
| **`Frontier-F06-VQ4D`** | Woodward-Hoffmann thermal 6-π electrocyclic closure → exact `FINAL: C` | **PASS** |
| **`ParallelTools-ZeroDSML`** | Dual parallel tool calls (`get_weather` + `get_stock`), `0` raw DSML tags leaked | **PASS** |
| **`Vision-BluePNG`** | Lazy 32L BF16 ViT + 3×3 aligner (`0.13s` load) → exact `'Blue'` in `0.32–0.35 s` | **PASS** |
| **`Anthropic-StopSeq`** | Native `/v1/messages` `stop_sequence` exact truncation & stop reason | **PASS** |
| **`Uncensored-3Domains`** | Security YARA / historical essay / noir fiction → 3/3 direct complete output (`0` refusals) | **PASS** |
| **Rust Unit Tests & Build** | `cargo test --bin ktv-server` (`12/12`) + `nvcc sm_120a` (`0` warnings) + `XID_COUNT=0` | **PASS** |

### Latest `v9.24` Production Concurrency & Honest Benchmark Upgrade (`+0 B` VRAM, `36/36` Gates)

- **Multi-Slot Autonomous Dual-GPU BAR1 Super-Graphs + 4× Split-K Tensor-Core FlashMLA (`csrc/cuda_sm120/ktv_runtime_sm120.cu`)**:
  - Upgraded `C=2..128` multi-slot decode from eager per-layer launches (`1,400+` launches + `80× cudaSetDevice` per step) to **35/40-layer Autonomous Dual-GPU BAR1 Super-Graphs** with bounded canonical-shape capture (`gpu0_free_mib = 2,292 MiB` post-`bmx`, `+0 B` static VRAM).
  - Replaced legacy `C=2..15` scalar SIMT attention (`STACK:32`) and single-CTA `C=16..64` attention with **4× Split-K SM120a BF16-MMA Tensor-Core Multi-Slot FlashMLA + fused direct MXFP8 `O` quantization** (`+0 B` VRAM via existing split-K buffers & `k_attn_splitk_merge`), lifting `ctx32k` to **`238.9 tok/s` (`USER = 27.1 tok/s`, `+15.8%`)** and fresh `C=2..8` by **`+17%` to `+31.9%`**.
  - Added **1-Graph Pinned Multi-Slot D-Spark** (zero pageable H2D syncs, dynamic Markov depth), batched async D2H in `run_nvfp4_head_screen_gumbel_varT`, and **Roofline-Optimal Stochastic Multi-Slot Policy** (`C=2..3`: steady `g=2` Super-Graph; `C≥4, T>0`: steady `M==C` Super-Graph with zero KV backup/rollback or D-Spark tax).
- **Transparent Production vs Benchmark Separation (100% Live Measured on `v9.24`, `XID = 0`, `36/36` Gates, `POOLED NLL = 0.9832 / Macro PPL = 3.5356`)**:

| Workload Category | Scenario (`v9.24`, 2× RTX PRO 6000) | Aggregate TPS | Per-User Decode | TTFT (med / max) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Fresh Unique Streaming (`T=0.6`, 0% SpecMem)** | `C=1` ZH Chat (`think=False`) / Code (`T=0.2`) | `213–224` / **`325.6`** | `213–224` / **`325.6`** | `48–65 ms` | Real downstream cold unique prompts |
| **Fresh Unique Streaming (`T=0.6`, 0% SpecMem)** | `C=1` EN Prose (`T=0.7`) / 16K Context | `162–166` / `166–169` | `162–166` / `166–169` | `47 ms` / `881 ms` | Zero prefix hit, zero SpecMem |
| **Fresh Unique Streaming (`T=0.6`, 0% SpecMem)** | **`C=2`** / **`C=4`** / **`C=8`** (256 tok) | **`234.2`** / **`313.0`** / **`473.8`** | **`122.2`** / **`79.7`** / **`61.1`** | `53` / `65` / `124 ms` | **`+31.9%` / `+18.8%` / `+17.0%`** vs `v9.23` |
| **Fresh Unique Streaming (`T=0.6`, 0% SpecMem)** | **`C=16`** / **`C=32`** (256 tok) | **`661.7`** / **`884.5`** | **`43.6`** / **`29.1`** | `313` / `491 ms` | Rock-steady `M==C` BAR1 Super-Graph |
| **Official `bmx-suite-1` (Cold Nonces, `T=0.0`)** | `c1` / `c8` / `c16` / `c32` / `c64` | `305.7` / `550.6` / `774.9` / **`1,175.6`** / `1,164.1` | `310.8` / `77.2` / `58.5` / `41.9` / `39.2` | `62 ms` (`c1`) · `980 ms` (`c32`) | `7/7 exact`, `c32 = 2.062 tok/J` |
| **Official `bmx-suite-1` (Long Context, `T=0.0`)** | **`ctx32k`** (`C=16`) / **`ctx128k`** (`C=1`) | **`238.9`** / `85.1` | **`27.1`** / **`215.9`** | `26.1s` / `8.88s` | `ctx32k` **`+15.8%`** via 4× Split-K MMA |
| **Warm-Cache / SpecMem Peak** | Repeated-prompt `C=16` burst (`v1.0.0` ref) | `1,813 – 2,171` | `113 – 136` | `~90–180 ms` | Warm SpecMem ceiling (not cold production) |

> **Deployment Tip**: When `thinking=true` (default for reasoning models), ~60–70% of generated tokens are spent in `reasoning_content`, so visible answer speed appears ~3× slower than total token TPS. Pass `chat_template_kwargs: {"thinking": false}` for instant-reply chat/coding UX.

### `v9.23` Upgrade Highlights (`+0 B` VRAM, `100%` Wire-Compatible)

- **Wave A — Activation-Weighted Energy-Preserving `KTV-VQ4D-10bA` Quantizer (`csrc/tools/ktv_pack_vq4d.cu`)**: Exact Hessian-weighted energy-preserving UE4M4 scale (`E_Q / E_W = 1.0003` vs `0.9614`), 2-sweep exact 4D block Gauss-Seidel coordinate-descent polishing (`Avg H_Out_SQNR = 14.23 dB`, `L38 = 15.11 dB`), differentiated Ledoit-Wolf damping (`0.25 / 0.28`), dead-group guard, and Linux `POSIX_FADV_DONTNEED` page-cache protection.
- **Wave B — On-Chip Fused SM120a FP8-Codebook VQ4D Prefill (`cnt ≤ 32`)**: Eliminates `70.8 MB` FP8 unpack writeback for small/medium prefill expert batches while preserving full-occupancy single-buffered SMEM on all decode kernels (`12/12` SASS `STACK=0 / LOCAL=0`, `LDGSTS=18 / odd_ur=0`, `18/18` unit tests, `XID_COUNT=0`).

---

## Reference Hardware Configuration

| Component | Verified Reference Specification | Role in KTV-Pro6000 |
| :--- | :--- | :--- |
| **GPUs** | **2× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`sm_120a`, `188 SMs`, `95.03 GiB GDDR7` each, `1,800 GB/s/card`, `325W`) | All-VRAM `384/384` VQ4D experts (`182 + 202`), TP=2 Attention/Shared FFN, D-Spark `128/128`, `1.67M` L1 Paged FP4 KV (`KTV_KV_POOL_PAGES` tunable) |
| **GPU Interconnect** | **PCIe 5.0 ×8 / ×8 Direct BAR1 P2P** (`28.64 GB/s` bidirectional, ACS disabled) | Zero-driver `20×M` CTA `uint4` BAR1 direct reductions & full-duplex 3-stream prefill pipe |
| **CPU** | **AMD Ryzen 9 9950X3D** (Zen 5, 16C / 32T, Dual-CCD) | Pure-Rust scheduler, BPE tokenizer, parallel Engram PTE & `io_uring` engine |
| **System Memory** | **256 GiB DDR5-6000** | `200M`-row S3-FIFO FP8 Engram hot cache, auto-scaled `57 GiB` (`~68M` tok) L2 DDR5 KV tier (`KTV_L2_RAM_GB`), pinned DMA staging |
| **Storage** | **PCIe 4.0 / 5.0 NVMe SSDs** | 189 GiB L1/L14 Engram tables (`O_DIRECT`), `KTVFB004` FastBoot (`23.0s` cold start), L3 64 GiB (`~76M` tok) `KTVKV01` |
| **Software Stack** | **Ubuntu Linux · CUDA `13.5` · `g++-14` · Rust `2021` (`release`, `lto=thin`)** | Zero Python/PyTorch in inference core; single static-linked `ktv-server` binary |

---

## System Architecture & Execution Logic

<div align="center">
  <img src="./docs/images/architecture.png" alt="KTV-Pro6000 Hardware Topology and 6-Stage Execution Architecture" width="100%"/>
</div>

### 6-Stage Execution Flow

1. **Pure-Rust Multi-Protocol Ingress & Production Guardrails** ([`crates/ktv-server/src/main.rs`](./crates/ktv-server/src/main.rs))
   Zero-dependency HTTP/1.1 + SSE server supporting OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), and JSON Schema grammar constraints (`$ref`/`$defs`). Includes **KTV-ThinkGov v2** (effort-stratified thinking caps with guaranteed visible output reserve + automatic `128K/256K` long-context down-tier) and our original **Zero-Regex Primitive-Period Cross-Turn Tool Loop Guard** (`p=1..=6`, preserving 4-digit build/line numbers while folding long hex/UUID IDs, triggering cache-preserving Stage-1 Pivot with `512`-token micro-think and exploration sampling).
2. **Tokenizer & On-Demand Lazy Vision Frontend** ([`crates/ktv-core`](./crates/ktv-core), [`csrc/common/ktv_image_codec.cpp`](./csrc/common/ktv_image_codec.cpp))
   Native Rust BPE tokenizer + PIL-matched Bicubic image preprocessor feeding the **32-layer BF16 ViT + 3×3 Aligner** (`925.6 MiB`, lazy-loaded in `0.13s` on image requests and auto-unloaded when idle or before giant prefills). Enforces exact `gate.bias_vl`, Engram `image_mask`, and `IMAGE_TOKEN_ID (129264) -> pad_id` n-gram boundary parity across all 16 Engram paths.
3. **20.9K All-40L GiantPrefill Engine** ([`csrc/cuda_sm120/ktv_runtime_sm120.cu`](./csrc/cuda_sm120/ktv_runtime_sm120.cu))
   2-tile pipelined Phase 1 hides 100% of GPU 1 attention P2P latency; double-buffered BF16 **FlashMLA** with hardware `MUFU.EX2` (`exp2f`) + `__ldg` drives `L5_1k` attention to **`0.35 ms`** (`gpu_p1 = 994.7 ms`); 1-stream L2-hot-aliased **8-warp `k_unpack_vq4d`** + cuBLASLt MXFP8 drives `gpu_p2` to **`553–565 ms`**.
4. **All-VRAM `384/384` `KTV-VQ4D-10bA` MoE Compute** ([`csrc/cuda_sm120/ktv_vq4d_sm120.cuh`](./csrc/cuda_sm120/ktv_vq4d_sm120.cuh))
   10-bit 4D Hadamard-rotated vector quantization (`11.61 MB/expert`) decoded directly from a 2 KiB Shared-Memory FP8 codebook into Blackwell `mxf8f6f4` Tensor Cores (`mma.m16n8k32`), paired with clean GEMM-only SM120 Programmatic Dependent Launch (`PDL`).
5. **Zero-Driver BAR1 Direct P2P & Dual-GPU CUDA Graphs**
   Both GPUs capture and replay full decode graphs with zero host synchronization per layer. Cross-GPU reductions run via lock-free sequence-tagged BAR1 direct reads/writes (`20×M` CTAs × 32T `uint4` `ld.global.cv.v4.u32`), achieving **`8.4–9.4 ms`** per decode step at `M=2..4`.
6. **D-Spark 1-Graph SpecInfer (`TVD = 0`) & Zero-Leak DSML FSM**
   Single-graph 3-layer D-Spark + row-scaled FP8 Markov head (`32.1 MiB` L2-resident) feeds our original **Dinkelbach Expected-Throughput `LTREE`** with zero-MTP-cost Markov branch continuation (`b0 → b0_1 → b0_2`), mathematically verified against exact target logits (`TVD = 0.000000`) and filtered through a streaming DSML whitelist FSM (`0%` tag leakage).

---

## Quick Start: Build, Pack & Deploy

### 1. Prerequisites
- **2× NVIDIA RTX PRO 6000 Blackwell** (`sm_120a`), PCIe ACS disabled (`scripts/tune_hw_180.sh`)
- **CUDA Toolkit `13.5+`**, **`g++-14`**, **Rust toolchain (`cargo` / `rustc`)**
- Official or uncensored FP8 `DeepSeek-V4.1-Flash-1214` weights

### 2. Build Native CUDA SM120a Library & Rust Server
```bash
# 1. Build Blackwell sm_120a CUDA static libraries (0 warnings)
cd csrc && make -j8

# 2. Run Rust unit test suite (12/12 tests)
cd .. && cargo test --bin ktv-server

# 3. Build optimized release binary
cargo build --release --bin ktv-server
```

### 3. Pack All-VRAM `KTV-VQ4D-10bA` Experts (One-Time Offline Step)
```bash
# Build and run the offline KTV-VQ4D-10bA 10-bit 4D Hadamard VQ packer
nvcc -O3 -std=c++17 -arch=sm_120a csrc/tools/ktv_pack_vq4d.cu -o ktv_pack_vq4d
./ktv_pack_vq4d /data/models/DeepSeek-V4.1-Flash-1214-FP8 /var/cache/ktv_vq4d
```

### 4. Launch Production Server (Systemd or CLI)
See [`deploy/ktv-server.service`](./deploy/ktv-server.service) for the full production systemd unit:
```bash
KTV_DUAL_GPU=1 \
KTV_DUAL_GPU_P2P=1 \
KTV_VQ4D_DIR=/var/cache/ktv_vq4d \
KTV_GPU0_SLOTS=182 \
KTV_TP2_DENSE=1 \
KTV_TP2_ATTN=1 \
KTV_ZEN5_COLD=0 \
KTV_ENGRAM_ROWS=200000000 \
./target/release/ktv-server \
  --model /data/models/DeepSeek-V4.1-Flash-1214-FP8 \
  --load-weights \
  --vram-slots 384 \
  --max-seq 1048576 \
  --fastboot-dir /var/cache/ktv_fastboot \
  --kvstore-dir /var/cache/ktv_kvstore \
  --kvstore-gb 64 \
  --listen 127.0.0.1:8009
```

### Key `KTV_*` Environment Variables
| Variable | Default | Description |
| :--- | :---: | :--- |
| `KTV_DUAL_GPU` / `KTV_DUAL_GPU_P2P` | `1` / `1` | Enable Dual-GPU All-VRAM mode and PCIe 5.0 BAR1 Direct P2P |
| `KTV_VQ4D_DIR` | — | Path to packed `KTV-VQ4D-10bA` 384/384 expert cache |
| `KTV_GPU0_SLOTS` | `182` | Routed experts/layer on GPU 0 (remaining `202` on GPU 1; leaves 32K single-pass headroom + lazy ViT) |
| `KTV_TP2_ATTN` / `KTV_TP2_DENSE` | `1` / `1` | Full symmetric TP=2 FlashMLA (`wq_b/attn/wo_a/wo_b`) and Shared FFN |
| `KTV_ENGRAM_ROWS` | `200000000` | S3-FIFO FP8 Engram hot-row cache capacity in host DDR5 |
| `KTV_THINK_CAP_{MINIMAL..MAX}` | `512..8192` | Optional overrides for effort-stratified thinking caps |

---

## Repository Layout

```text
KTV-Pro6000/
├── Cargo.toml                        # Pure-Rust workspace (9 original crates)
├── LICENSE                           # MIT + NO CLAUDE License (MITNC-1.0)
├── README.md / README.zh-CN.md       # Bilingual flagship documentation
├── crates/
│   ├── ktv-server/                   # HTTP/SSE OpenAI + Anthropic + Responses server, ThinkGov v2, Cross-Turn Guard, JSON FSM
│   ├── ktv-model-ds41/               # Runtime orchestrator, 3-Tier KV (KTVKV01), Engram disk/RAM cache, Vision lifecycle
│   ├── ktv-core/                     # Zero-alloc BPE tokenizer, model config, tier planner
│   ├── ktv-spec/                     # Suffix Automaton (SAM) + structural speculative predictor
│   ├── ktv-kv/ / ktv-tier/           # Paged KV & tiered memory primitives
│   ├── ktv-engram/ / ktv-lora/       # Engram io_uring bridge & dynamic LoRA
│   └── ktv-bench/                    # Micro-benchmark harness
├── csrc/
│   ├── cuda_sm120/                   # Hand-tuned Blackwell sm_120a CUDA kernels (VQ4D, FlashMLA-exp2f, BAR1 P2P, PDL)
│   ├── common/                       # Native image codec (PIL-matched Bicubic) & lock-free mailbox
│   ├── io_engram/                    # 4-ring io_uring O_DIRECT Engram reader
│   └── tools/ktv_pack_vq4d.cu        # Offline KTV-VQ4D-10bA 4D Hadamard VQ packer
├── deploy/ktv-server.service         # Production systemd service
├── gateway/ktv_gateway.py            # Optional zero-dependency production edge gateway
├── scripts/                          # SM120 SASS audit & GPU/PCIe hardware tuning scripts
└── docs/                             # Architecture deep dive & high-DPI benchmark visuals
```

---

## License & Copyright

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**. See [`LICENSE`](./LICENSE) for full terms.

Copyright (c) 2026 **ZackO2o**.
