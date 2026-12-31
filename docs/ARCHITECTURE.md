# KTV Architecture — Clean-Room Heterogeneous Full-Weight DeepSeek-V4.1-Flash-1214 Engine

## 1. Target Workstation (`2× NVIDIA RTX PRO 6000 Blackwell Max-Q`)
- **GPU**: 1× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120 / sm_120a`, `95.59 GiB` usable GDDR7, `1,792 GB/s`, `PCIe 5.0 ×16`, `325W`)
- **CPU**: AMD Ryzen 9 9950X3D (`16C/32T`, Zen 5 native 512-bit AVX-512 VBMI/BF16/VNNI)
  - **CCD0 (`0..7`, SMT `16..23`)**: `96 MiB` 3D V-Cache (`98,304 KiB`) → Cores `0–1` reserved for control plane, `ExclusiveExpertPool` directory, Engram hash index, SAM Recall automaton, and `io_uring` CQ poller.
  - **CCD1 (`8..15`, SMT `24..31`)**: `32 MiB` L3 high-boost (`5.76 GHz`) → Combined with CCD0 cores `2..7` as a **14-core physical worker pool (`2..15`)** with zero SMT contention and `_MM_HINT_NTA` non-temporal streaming loads.
- **RAM**: `256 GB` (`245 GiB` usable) symmetric dual-channel `DDR5-6000` (`4× 64 GB` EXPO).
- **Storage**: `PCIe 5.0 NVMe` with DRAM cache (`2 TB`, e.g. Samsung 9100 PRO) for unmodified HF `*.safetensors` + `189 GiB` Block-32 FP8 Engram cold rows.

## 2. Exclusive Three-Tier Memory Ledger (`VRAM ∩ RAM = ∅`)
- **L0 VRAM (`95.59 GiB`)**:
  - Fixed backbone + Shared + D-Spark + ViT + CSA2 1M KV (`3.125 GiB`) + CUDA Graph/DMA staging: `~27–29 GiB`
  - **Exclusive Hot Expert Arena**: `~67–68 GiB` (`~3,950` experts ≈ `98` slots/layer via skew-aware dynamic allocation)
- **L1 Host RAM (`245 GiB`)**:
  - All 40L × 384 MXFP4 experts (`268.9 GiB` raw → `~257 GiB` via 0-ULP `Scale2b`) minus `68 GiB` VRAM exclusive = **`~189 GiB` RAM exclusive (`0%` cold experts on NVMe)**
  - Pinned DMA + Mailbox + `64 MiB` bidirectional swap staging: `~4 GiB`
  - **Engram RAM Hot Row Cache**: `~44 GiB` (`~23%` of `189 GiB` Engram → `80%–90%+` hit rate)
  - OS + Zero-crate Rust runtime: `~4 GiB`
- **L2 NVMe (`O_DIRECT` 4-Ring `io_uring`)**:
  - Only the `10%–20%` Engram cold row misses (`L1/L14`), prefetched asynchronously during D-Spark draft generation so disk latency is hidden behind preceding layers.

## 3. Core Native Protocols
1. **`Scale2b` (`0-ULP` Lossless E8M0 Compression)**: 64-block groups (`1B base + 1B n_escapes + 16B 2-bit deltas + escape side-table`), branchless AVX-512 unpack with guaranteed bit-exact recovery for all 256 E8M0 values (`0x00..=0xFF`).
2. **`KtvGraphMailbox` (Single-Graph Lock-Free GPU↔CPU Handoff)**: 64B cacheline-aligned GPU-mapped Pinned struct using `st.release.sys.global.u64` / `ld.acquire.sys.global.u64` inside captured `cudaGraphExec_t`, overlapping GPU hot experts (`1,792 GB/s`) with 14-core Zen 5 AVX-512 cold experts (`Expert-Grouped Micro-Batching` for `M=1..12` speculative tokens).
3. **Pure-GPU Layer-Major Streaming Prefill**: Streams RAM experts over PCIe 5.0 x16 double buffers into SM120 native MXFP4 Tensor Cores (skipping L20..L39 on non-final macro-chunks via CSA2).
4. **Decoupled Super-Block Speculation (`TVD=0`)**: 3L D-Spark (`γ=5`) + CCD0 Suffix Automaton Recall (`stride=12`) + Stateless Counter-Based Gumbel-Max exact verification.
