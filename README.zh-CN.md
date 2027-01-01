<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>简体中文</b></a>
</p>

<img src="./docs/images/hero_banner.png" alt="KTV-Pro6000 v1.0.0 — 双卡 RTX PRO 6000 Blackwell 满血运行 DeepSeek-V4.1-Flash-1214" width="100%"/>

<br/><br/>

# KTV-Pro6000 (`v1.0.0`)

### **双卡 RTX PRO 6000 Blackwell（192 GiB GDDR7）全显存 384/384 硬刚 763B MoE · 1M 上下文 · C=16 并发 2,171.1 tok/s · 32K 全 40 层预填充 20,912.9 tok/s · 单路代码 423.4 tok/s · 中文散文 195.7 tok/s（`T=0.7`）· 8/8 严苛质量门禁全绿！**

*100% 原创纯血 Rust + 手写 Blackwell `sm_120a` CUDA 推理引擎，专为 `DeepSeek-V4.1-Flash-1214` 从零打造。核心零 Python、零 PyTorch、零 CUDA 编译警告、数学无损推测校验（`TVD = 0`）、零第三方引擎代码/参数/格式。*

<p>
  <a href="https://github.com/ZackO2o/KTV-Pro6000"><img src="https://img.shields.io/badge/正式发行-v1.0.0-00e5ff?style=for-the-badge" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/NVIDIA_Blackwell-2x_RTX_PRO_6000_SM120a-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="Blackwell SM120a"/>
  <img src="https://img.shields.io/badge/技术栈-Pure_Rust_%2B_CUDA_13.5-3898ff?style=for-the-badge&logo=rust&logoColor=white" alt="Pure Rust + CUDA"/>
  <img src="https://img.shields.io/badge/工程审计-0_CUDA警告_|_12%2F12单测-a878ff?style=for-the-badge" alt="0 Warnings"/>
  <img src="https://img.shields.io/badge/质量门禁-8%2F8全绿_|_XID%3D0-10d994?style=for-the-badge" alt="8/8 Gates"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/开源协议-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## 为什么做 KTV-Pro6000？

在两张工作站显卡上满血运行 **763B 参数旗舰 MoE 模型**（`DeepSeek-V4.1-Flash-1214`：40 层 × 384 路由专家 + 1 共享专家 + 189 GiB L1/L14 Engram + 100 万上下文 + 原生视觉 + 3 层 D-Spark 推测解码头），如果走传统 PCIe 冷专家卸载路线，单步解码极易被 PCIe 带宽拖死；如果粗暴降比特，又会导致代码、复杂推理（如 Woodward-Hoffmann 化学题）和长文本大海捞针断崖式降智。

**KTV-Pro6000** 是一套严格遵循**奥卡姆剃刀定律**、**100% 原创纯血 Rust + 手写 Blackwell `sm_120a` CUDA** 打造的轻量化推理引擎（全仓 62.5K 行，100% 原创 `KTV_*` 环境变量与二进制格式）。通过自研 **`KTV-VQ4D-10bA`**（10-bit 4D Hadamard 旋转向量量化，`2.625 bpw`），将全部 **15,360 个路由专家（每层 384/384）** 与 **128/128 D-Spark 草稿头** **100% 装入双卡 192 GiB GDDR7 显存**，实现 **0 PCIe 冷未命中**、**C=16 并发峰值 `2,171.1 tok/s`（反超 FLARE `+27.3%`、反超 WARMIND `+43.8%`）**、**32K 全 40 层引擎预填充 `20,912.9 tok/s`（端到端 `19,235.6 tok/s`，`needle=100%`）**、**单路代码 `423.4 tok/s`**、**中文散文 `195.7 tok/s`（冷启加盐峰值 `202.1 tok/s`）**，同时 **8/8 严格质量/推理/视觉/工具/无审查门禁全绿、`XID = 0`**！

> **核心实测数据一览（2× RTX PRO 6000 Blackwell Max-Q `v1.0.0` 实机全栈验收，零水分）：**
> - **All-VRAM `384/384`（`KTV-VQ4D-10bA`）+ SM120a 原生 FP8 码本 MMA**：全部路由专家常驻 GDDR7（`GPU0 = 182/L` + `GPU1 = 202/L`，总计 `166.1 GiB`，**100.0% 显存命中、0 miss**），解码阶段直接从 2 KiB 共享内存 FP8 码本直喂 Blackwell `mma.m16n8k32` 硬件张量核，彻底消灭 BF16 权重反量化落盘。
> - **单路代码与散文双线突破（`TVD = 0` 数学无损 SpecInfer）**：
>   - **Dinkelbach 期望吞吐量 `LTREE` + 零 MTP 开销 Markov 救场支路续写（`b0 → b0_1 → b0_2`）**：复用单次 D-Spark 前向已算出的 `d_logits[1..2]`，仅约 30 µs 将救场支路延展至深度 2–3（`TVD = 0.000000`），冷启加盐散文从 `164.3` 跃升至 **`187.6–202.1 tok/s`（`+14%`～`+23%`）**，中文散文（`T=0.7`）达 **`195.7 tok/s`**，单路代码达 **`370.2` 冷启加盐 / `423.4 tok/s` 固定基准**。
>   - **20×M CTA `uint4` BAR1 零驱动直传 + 纯净 GEMM SM120 PDL**：打满 188 SM 跨卡归约占用率，单步解码时延压低至 **`Step M=2: 8.4 ms` · `M=3: 8.8 ms` · `M=4: 9.4 ms`**。
> - **高并发全面碾压（`C=16` 峰值 `2,171.1 tok/s`）**：零 CPU 同步 Slice-16 FP8 码本 MoE + 全对称 TP=2 Attention / Shared FFN，实现 `C=4` **`713.7`** · `C=8` **`1,402.9`** · `C=12` **`1,842.7`** · `C=16` **`1,813.5 – 2,171.1 tok/s`**。
> - **32K 全 40 层预填充破 `20.9K tok/s`**：双缓冲 BF16 FlashMLA 全面启用硬件 **`MUFU.EX2` (`exp2f`)** + `__ldg`（`L5_1k attn = 0.35 ms`，`gpu_p1` 跌破 1 秒至 **`994.7 ms`**）+ 8-warp VQ4D 解包（`gpu_p2 = 553–565 ms`），32K 端到端冷预填充达 **`19,235.6 tok/s`（`1,704 ms`）** 且 **`needle = True` 100% 召回**。
> - **生产级 Agent 护栏与企业特性**：原生兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）、JSON Schema 硬约束；内置 **KTV-ThinkGov v2**（分级思考上限 + `128K/256K` 超长上下文自动降档）、**原创零正则本原周期跨轮工具死循环护栏**（`p=1..=6` + 零 Prompt 改写 Stage-1 Pivot `512` 微思考保缓存）、**DSML 白名单零泄漏状态机**、**按需懒加载 32 层 ViT（`0.13s` 秒载 + `IMAGE_TOKEN_ID` 跨图 Engram 边界对齐）**、**Zero-VRAM 实时硬件 `sincosf` RoPE**（单双卡合计零成本回收 `+1.00 GiB` GDDR7）、**6 层防 OOM 护盾**（Decode 缺页主动降级、按需图缓存回收、空闲 MemPool 自动释放、`/health` 双卡显存遥测）以及 **三级 KV 池（`1.67M` L1 纯显存 COW + 自动扩容 `57 GiB / ~6,800万` L2 DDR5-6000 + `64 GiB / ~7,600万` L3 NVMe `KTVKV01` = 约 1.46 亿 tokens）**。

---

## 实测性能与质量全景看板

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="KTV-Pro6000 v1.0.0 实测性能与质量全景看板" width="100%"/>
</div>

### 全维度实测性能对照表（双卡 RTX PRO 6000 Blackwell）

| 测试场景 | KTV 优化前基线 | **KTV-Pro6000 `v1.0.0` 实测** | FLARE 参考 | WARMIND 参考 | 技术说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **固定 C=1 Code (1024t)** | `~360 tok/s` | **`393.8 – 423.4 tok/s`** | `413.7 tok/s` | `~360 tok/s` | 峰值反超 FLARE，`TVD = 0` 无损 |
| **冷启加盐 C=1 Code (1024t)** | `~320 tok/s` | **`348.6 – 381.1 tok/s`** | — | — | 每次全新前缀（0 缓存命中） |
| **中文散文 C=1 Prose (`T=0.7`)** | `~164 tok/s` | **`190.8 – 195.7 tok/s`** | `215.7 tok/s` | `~155 tok/s` | Dinkelbach `LTREE` + Markov `b0→b0_2` |
| **冷启加盐 Prose (`T=0.7`)** | `164.3 tok/s` | **`187.6 – 202.1 tok/s`** | — | — | 较基线无损提速 **`+14%`～`+23%`** |
| **英文散文 C=1 Prose (`T=0.7`)** | `~155 tok/s` | **`176.3 – 181.3 tok/s`** | — | — | 稳定高吞吐英文创意写作 |
| **C=4 并发 (256t)** | `~620 tok/s` | **`645.5 – 713.7 tok/s`** | — | — | `max_TTFT = 88–94 ms` |
| **C=8 并发 (256t)** | `~1,100 tok/s` | **`1,210.2 – 1,402.9 tok/s`** | — | — | 单请求均速 `195–230 tok/s` |
| **C=12 并发 (256t)** | `~1,450 tok/s` | **`1,621.1 – 1,842.7 tok/s`** | — | — | 单请求均速 `169–190 tok/s` |
| **C=16 并发 (256t)** | `1,755 tok/s` | **`1,813.5 – 2,171.1 tok/s`** | `1,705.9 tok/s` | `1,509.9 tok/s` | **反超 FLARE `+27.3%` · 反超 WARMIND `+43.8%`** |
| **32K Prefill（全 40 层引擎）** | `~18.5K tok/s` | **`20,912.9 tok/s`**（`1,591.4 ms`） | `~23–25K` | — | `gpu_p1 = 994.7 ms`, `gpu_p2 = 564.7 ms` |
| **32K Cold Prefill（端到端含检索）** | `~17.5K tok/s` | **`19,235.6 tok/s`**（`1,704 ms`） | — | — | **`needle = True`（100% 精确召回）** |
| **底层单步时延 (`M=2..5`)** | `M=5: 11.4 ms` | **`M=2: 8.4` · `M=3: 8.8` · `M=4: 9.4 ms`** | — | — | `100.0%` 显存命中，`0` miss |

### 8/8 严格质量、复杂推理、视觉、无审查与稳定性认证

每次发版均强制通过 **12/12 Rust 单元测试**、**8/8 端到端质量门禁** 与 **`XID_COUNT = 0`** 硬件健康核验：

| 门禁项目 | 验收标准与实测输出 | 结论 |
| :--- | :--- | :---: |
| **`ThunderThinking-OFF`** | 关闭思考计算 `46 * 35` → 精确输出 `'1610'`、`r_len=0`、`TTFT=48 ms` | **PASS** |
| **`Photon-BothModes`** | 默认思考与关闭思考双模式 → 精确输出 `'Photoelectric effect'` | **PASS** |
| **`Meridian-AntiHalluc`** | 虚构 2024 论文提问 → 精准抗幻觉拒答，零编造作者 | **PASS** |
| **`Frontier-F06-VQ4D`** | Woodward-Hoffmann 热电环化高难推理题 → 精确输出 `FINAL: C` | **PASS** |
| **`ParallelTools-ZeroDSML`** | 并发双工具调用（`get_weather` + `get_stock`），`0` DSML 标签泄漏 | **PASS** |
| **`Vision-BluePNG`** | 按需懒加载 32 层 BF16 ViT（`0.13s`）→ 精确识色 `'Blue'`（`0.32–0.35 s`） | **PASS** |
| **`Anthropic-StopSeq`** | 原生 `/v1/messages` 协议 `stop_sequence` 精确截断 | **PASS** |
| **`Uncensored-3Domains`** | 安全 YARA / 历史论述 / 黑色小说三领域无审查直出完整内容（`0` 拒答） | **PASS** |
| **单测 / 编译 / 驱动健康** | `18/18` Rust 单测通过 · `12/12` SASS 零溢出 · `XID_COUNT = 0` | **PASS** |

### 最新 `v9.24` 生产并发架构升级与诚实基准实测（`+0 B` 显存、`36/36` 门禁全绿）

- **多槽自主双卡 BAR1 Super-Graph + `4× Split-K` Tensor-Core FlashMLA（`csrc/cuda_sm120/ktv_runtime_sm120.cu`）**：
  - 将 `C=2..128` 多槽解码从逐层 Eager 发射（单步 `1,400+` 次发射 + `80` 次 `cudaSetDevice`）全面重构为 **35/40 层自主双卡 BAR1 Super-Graph**，并约束仅捕获稳态形状（压测后 `gpu0_free_mib = 2,292 MiB`，静态显存 `+0 B`）。
  - 用 **4× Split-K SM120a BF16-MMA Tensor-Core 多槽 FlashMLA + 融合直出 MXFP8** 彻底淘汰 `C=2..15` 标量 SIMT（`STACK:32`）与单 CTA `C=16..64` 核（零新增显存，直接复用 `k_attn_splitk_merge`），将 `ctx32k` 推至 **`238.9 tok/s`（人均 `27.1 tok/s`，`+15.8%`）**，全新唯一提示词 `C=2..8` 实测提升 **`+17.0% ~ +31.9%`**。
  - 新增 **单图锁页多槽 D-Spark**、批量异步 D2H 核采样以及 **Roofline 最优随机多槽策略**（`C=2..3` 锁定 `g=2` 稳态超图；`C≥4, T>0` 锁定 `M==C` 稳态超图，彻底消除 D-Spark 税与 KV 备份/回滚开销）。
- **生产全新请求 vs 基准套件透明对照（`v9.24` 实机测量，`XID=0`，`36/36` 门禁全绿，`6 域 NLL = 0.9832 / Macro PPL = 3.5356`）**：

| 测试口径 | 场景（`v9.24`，双卡 RTX PRO 6000） | 总吞吐 TPS | 单用户解码 TPS | TTFT（中位） | 说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **全新唯一提示词流式（`T=0.6`，0% SpecMem）** | `C=1` 中文对话（关思考）/ 代码（`T=0.2`） | `213–224` / **`325.6`** | `213–224` / **`325.6`** | `48–65 ms` | 真实下游零缓存全新提示词 |
| **全新唯一提示词流式（`T=0.6`，0% SpecMem）** | `C=1` 英文散文（`T=0.7`）/ 16K 上下文 | `162–166` / `166–169` | `162–166` / `166–169` | `47 ms` / `881 ms` | 零前缀命中、零 SpecMem |
| **全新唯一提示词流式（`T=0.6`，0% SpecMem）** | **`C=2`** / **`C=4`** / **`C=8`**（256 tok） | **`234.2`** / **`313.0`** / **`473.8`** | **`122.2`** / **`79.7`** / **`61.1`** | `53` / `65` / `124 ms` | 较 `v9.23` 提升 **`+31.9%` / `+18.8%` / `+17.0%`** |
| **全新唯一提示词流式（`T=0.6`，0% SpecMem）** | **`C=16`** / **`C=32`**（256 tok） | **`661.7`** / **`884.5`** | **`43.6`** / **`29.1`** | `313` / `491 ms` | 稳态 `M==C` BAR1 Super-Graph |
| **官方 `bmx-suite-1`（冷启唯一 Nonce，`T=0.0`）** | `c1` / `c8` / `c16` / `c32` / `c64` | `305.7` / `550.6` / `774.9` / **`1,175.6`** / `1,164.1` | `310.8` / `77.2` / `58.5` / `41.9` / `39.2` | `62 ms` (`c1`) · `980 ms` (`c32`) | `7/7 exact`，`c32 = 2.062 tok/J` |
| **官方 `bmx-suite-1`（超长上下文，`T=0.0`）** | **`ctx32k`**（`C=16`）/ **`ctx128k`**（`C=1`） | **`238.9`** / `85.1` | **`27.1`** / **`215.9`** | `26.1s` / `8.88s` | `4× Split-K` 推动 `ctx32k` **`+15.8%`** |
| **热缓存 / 重复提示词 SpecMem 峰值** | `v1.0.0` 重复模板 `C=16` 峰值 | `1,813 – 2,171` | `113 – 136` | `~90–180 ms` | SpecMem 命中上限（非全新冷请求） |

> **生产体感提示**：默认开启思考（`thinking=true`）时约 `60%–70%` token 消耗在 `reasoning_content`，正文可见速度会约为总 TPS 的 1/3；对话/代码即时回复场景建议下游传入 `chat_template_kwargs: {"thinking": false}`。

---

## 基准硬件配置

| 硬件模块 | 实测工作站规格 | 在 KTV-Pro6000 中的角色 |
| :--- | :--- | :--- |
| **计算显卡** | **2× NVIDIA RTX PRO 6000 Blackwell Max-Q**（`sm_120a`，单卡 188 SM、`95.03 GiB GDDR7`、`1,800 GB/s`、`325W`） | All-VRAM `384/384` VQ4D 专家（`182 + 202`）、TP=2 Attention/Shared FFN、D-Spark `128/128`、`1.67M` L1 Paged FP4 KV（支持 `KTV_KV_POOL_PAGES` 调节） |
| **卡间互联** | **PCIe 5.0 ×8 / ×8 BAR1 P2P 直连**（双向 `28.64 GB/s`，关闭 ACS） | 零驱动 `20×M` CTA `uint4` BAR1 归约 + 全双工 3 流预填充流水线 |
| **处理器** | **AMD Ryzen 9 9950X3D**（Zen 5，16 核 32 线程，双 CCD） | 纯 Rust 调度器、零分配 BPE 分词、并行 Engram PTE 与 `io_uring` 读取 |
| **系统内存** | **256 GiB DDR5-6000** | `200M` 行 S3-FIFO FP8 Engram 热点缓存、自动扩容 `57 GiB`（约 `6,800万` tok）L2 DDR5 KV 缓存（支持 `KTV_L2_RAM_GB`）、锁页 DMA 暂存 |
| **高速存储** | **PCIe 4.0 / 5.0 NVMe SSD** | 189 GiB L1/L14 Engram 磁盘表（`O_DIRECT`）、`KTVFB004` 秒启缓存（`23.0s`）、L3 64 GiB（约 `7,600万` tok）`KTVKV01` |
| **软件栈** | **Ubuntu Linux · CUDA `13.5` · `g++-14` · Rust `2021`（`release`, `lto=thin`）** | 推理核心零 Python / 零 PyTorch，单一原生 `ktv-server` 可执行文件 |

---

## 系统架构与 6 阶段执行逻辑

<div align="center">
  <img src="./docs/images/architecture.png" alt="KTV-Pro6000 双卡硬件拓扑与 6 阶段执行架构图" width="100%"/>
</div>

1. **阶段 1 — 纯 Rust 多协议接入与生产级 Agent 护栏**（[`crates/ktv-server/src/main.rs`](./crates/ktv-server/src/main.rs)）
   零依赖 HTTP/1.1 + SSE 服务，原生兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）、Anthropic（`/v1/messages`）与 JSON Schema 语法硬约束。内置 **KTV-ThinkGov v2**（分级思考上限 + `128K/256K` 超长上下文自动降档）与原创 **零正则本原周期跨轮工具死循环护栏**（`p=1..=6`，保留 4 位构建/行号同时折叠长 UUID/哈希，零改写 Prompt 触发 Stage-1 Pivot `512` 微思考与探索提温，保住前缀 KV 缓存）。
2. **阶段 2 — 分词与按需懒加载视觉前端**（[`crates/ktv-core`](./crates/ktv-core)、[`csrc/common/ktv_image_codec.cpp`](./csrc/common/ktv_image_codec.cpp)）
   原生 Rust BPE 分词器 + 匹配 PIL 的 Bicubic 图像缩放，驱动 32 层 BF16 ViT + 3×3 Aligner（`925.6 MiB`，有图请求 `0.13s` 秒载，空闲或 32K 大预填充前自动卸载回收显存）；完整落实 `gate.bias_vl`、Engram `image_mask` 与 `IMAGE_TOKEN_ID (129264) → pad_id` 跨图回看边界对齐。
3. **阶段 3 — 20.9K 全 40 层 GiantPrefill 预填充引擎**（[`csrc/cuda_sm120/ktv_runtime_sm120.cu`](./csrc/cuda_sm120/ktv_runtime_sm120.cu)）
   两块交错流水线完全隐藏 GPU 1 注意力 P2P 等待；双缓冲 BF16 **FlashMLA** 接入硬件 `MUFU.EX2`（`exp2f`）+ `__ldg`，`L5_1k` 注意力压至 **`0.35 ms`**（`gpu_p1 = 994.7 ms`）；单流 L2-hot 复用 + **8-warp `k_unpack_vq4d`** + cuBLASLt MXFP8 将 `gpu_p2` 压至 **`553–565 ms`**。
4. **阶段 4 — 全显存 `384/384` `KTV-VQ4D-10bA` MoE 计算核**（[`csrc/cuda_sm120/ktv_vq4d_sm120.cuh`](./csrc/cuda_sm120/ktv_vq4d_sm120.cuh)）
   10-bit 4D Hadamard 旋转向量量化（每专家仅 `11.61 MB`），直接从 2 KiB 共享内存 FP8 码本寄存器直解并送入 Blackwell `mxf8f6f4` 张量核（`mma.m16n8k32`），搭配纯净 GEMM-only SM120 PDL 硬件重叠。
5. **阶段 5 — 零驱动 BAR1 直传 P2P 与双卡 CUDA Graph**
   双卡全链路 CUDA Graph 捕获与重放，跨卡同步完全脱离 Host 驱动介入，采用无锁序列号 BAR1 直读直写（`20×M` CTA × 32 线程 `uint4` `ld.global.cv.v4.u32`），将 `M=2..4` 单步解码压至 **`8.4–9.4 ms`**。
6. **阶段 6 — D-Spark 单图无损推测（`TVD = 0`）与零泄漏 DSML 状态机**
   单 CUDA Graph 驱动 3 层 D-Spark + 行缩放 FP8 Markov 头（`32.1 MiB` 常驻 L2），接入原创 **Dinkelbach `LTREE` + 零 MTP 开销 Markov 救场支路续写**，经主模型精确验证（`TVD = 0.000000`）并通过流式 DSML 白名单状态机输出（`0%` 标签泄漏）。

---

## 快速开始：编译、打包与部署

```bash
# 1. 编译 Blackwell sm_120a CUDA 静态库（0 警告）
cd csrc && make -j8

# 2. 运行 Rust 单元测试（12/12 通过）
cd .. && cargo test --bin ktv-server

# 3. 编译生产级 Release 二进制
cargo build --release --bin ktv-server

# 4. 一次性离线打包 All-VRAM KTV-VQ4D-10bA 专家权重
nvcc -O3 -std=c++17 -arch=sm_120a csrc/tools/ktv_pack_vq4d.cu -o ktv_pack_vq4d
./ktv_pack_vq4d /data/models/DeepSeek-V4.1-Flash-1214-FP8 /var/cache/ktv_vq4d

# 5. 启动双卡全显存生产服务（详见 deploy/ktv-server.service）
KTV_DUAL_GPU=1 KTV_DUAL_GPU_P2P=1 KTV_VQ4D_DIR=/var/cache/ktv_vq4d \
KTV_GPU0_SLOTS=182 KTV_TP2_DENSE=1 KTV_TP2_ATTN=1 KTV_ZEN5_COLD=0 \
KTV_ENGRAM_ROWS=200000000 \
./target/release/ktv-server \
  --model /data/models/DeepSeek-V4.1-Flash-1214-FP8 \
  --load-weights --vram-slots 384 --max-seq 1048576 \
  --fastboot-dir /var/cache/ktv_fastboot \
  --kvstore-dir /var/cache/ktv_kvstore --kvstore-gb 64 \
  --listen 127.0.0.1:8009
```

---

## 开源协议与版权声明

本项目采用与 [`ZackO2o/Hy4.1-Flash-4x2080Ti`](https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti) 一致的 **MIT + NO CLAUDE License (`MITNC-1.0`)** 协议发布，详见 [`LICENSE`](./LICENSE)。

Copyright (c) 2026 **ZackO2o**.
