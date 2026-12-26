<div align="center">

# OminiX-Ascend

**华为 Ascend 910B1 / 910B2（CANN 9.3）零 Python、零 `llama.cpp` 原生多模态 AI 推理引擎套件**

[English](README.md) | **简体中文**

</div>

---

**OminiX-Ascend** 是 [OminiX](https://github.com/OminiX-ai) 生态面向 **华为 Atlas 800T A2（8× / 16× Ascend 910B1 & 910B2，64 GiB HBM，CANN 9.3.0）** 的统一原生 AI 推理仓库。项目已全面整合 **纯 Rust 大语言模型 Workspace** 与 **原生 C++ 多模态引擎**，直调 Ascend ACLNN、HCCL 与 `AclGraph`——**零 Python、零 PyTorch、零 Docker、零 `llama.cpp`**——并统一共享独立轻量 Ascend C 算子底座 **[OminiX-ai/ominix-aiv-kernels](https://github.com/OminiX-ai/ominix-aiv-kernels)**（单 ELF 内置 **28 个 `dav-c220-vec` 通用融合 AIV 算子**，同时提供纯 C99/CMake 与零依赖 Rust 绑定，跨全部 7 个模型家族复用 36 处热路径算子调用）。

> **彻底去 `llama.cpp` 说明：** `main` 分支已完全移除历史 `llama.cpp` 遗留代码，全部 7 套原生 CANN 9.3 引擎平级排列在仓库根目录；旧版 `llama.cpp` / `ggml-cann` / `ominix_diffusion` 代码归档保留在 `legacy-llamacpp` 分支。

---

## 架构概览

![OminiX-Ascend 架构图](media/OminiX_framework.png)

### 核心突破

1. **真无损 1M（`1,048,576`）超长上下文窗口（`deepseek-v41-ascend/`）**
   - **三池 SWA 环形 KV Cache**：将 HBM KV 解耦为 3 个独立内存池（`SWA Ring`、`C1 Long KV`、`C2 Long KV`），支持无损滑动窗口环形回收——单条满载 `1,048,576` token 上下文仅需每卡约 `2.89 GiB` Long KV + `2–3` 个活跃 SWA 块（零截断、零有损量化，全程保持 `AclGraph` + DSpark MTP `K=5`）。
   - 单机 8× Ascend 910B2 实测通过 `768K` 与 `1,000K` 全位置大海捞针与边界填充测试（所有生成 token `logprob = -0.00`，1M APC 命中 **`4.26–4.48 s`**，零 KV 泄漏）。
2. **完全兼容 LMKDN 的三级本地 KV 缓存（`L1 HBM <-> L2 1 TB RAM <-> L3 2 TB NVMe SSD`）**
   - 直接基于 `lmkdn::store::TieredKvStore`（`L15HostRam` + `L2LocalNvme` `FsKvStore`）构建，采用规范自定界 `LMKDN001` 帧格式与 **0-bit 无损 `WireDType::Bf16`** + IEEE-CRC32 校验。
   - 支持从 `DSV41_L3_SSD_DIR` 毫秒级仅读文件头启动水合（冷重启后立即在 `GET /v1/oasp/kv/directory` 广播 `tier: "ssd"`），配合异步非阻塞后台自动落盘与 **透明 `SSD -> RAM -> HBM` 自动回迁**（`36.3K` 前缀冷重启后自动回迁仅 **`1.97 s`**，对比 `8.24 s` 冷 Prefill 提速 **`4.2×`**，`min_lp = -0.0000`）。
3. **方案 B：活跃稀疏聚合主机内存 Long KV（`RamLongKvPool`）**
   - 将极小的 SWA 环形缓存与 INT8 `index_k` / F16 缩放因子常驻 HBM，把溢出活跃会话的 BF16 `long_kv[0..4]` 放入按需分页的每 DP 共享主机内存（`DSV41_ACTIVE_RAM_KV_GB=32` 额外扩展 **`+12.57M`** 活跃集群 tokens → 单机 8×910B2 总活跃 KV 容量达 **`14.76M` tokens**，可同时支撑 14+ 路满载 1M 活跃会话）。
   - 仅从主机内存聚合 QLI 选中的唯一 Top-512 BF16 行（解码单 token `<= 512 KiB`）至紧凑 HBM 临时区执行精确无损 `aclnnSparseFlashMla`（**32/32 硬件等价性用例 `max_diff = 0.000000`**，`81.6K` 纯 RAM 与 `37.5K` HBM→RAM 自动溢出实测 `min_lp = -0.0000`）；纯 HBM 批次保持 100% `AclGraph` + DSpark `K=5` 零额外开销。
4. **共享 `ominix-aiv-kernels` 算子底座 + 原生引擎级 OASP QoS**
   - 28 个共享 `dav-c220-vec` Ascend C 融合 AIV 算子配合各模型专属融合算子，单步消除上千次算子发射，默认 `HCCL_DETERMINISTIC=true` 确保 100% 字节级确定性推理。
   - 原生 OASP 协议（`/v1/oasp/{warm,pin,unpin,chat,reprioritize,kv/stats,kv/directory,kv/export,kv/import,kv/l2_*,kv/l3_*}`）在多租户 KV 冲刷下实现 **`42.98×` TTFT 加速**，在 Terminal-Bench 2.1 全量 87 题中带来 **`+4.60 pp`** 通过率提升。

---

## 原生引擎矩阵

| 引擎目录 | 支持模型家族 | 技术栈 | 硬件拓扑 | 核心能力与实测性能 |
| :--- | :--- | :--- | :--- | :--- |
| **`deepseek-v41-ascend/`** | **DeepSeek-V4.1-Flash**（`W4A8/BF16` + CPU Engram） | 纯 Rust + Ascend C（零 `ggml`） | 8× & 16× 910B1/910B2（`DP1/2`, `TP4/8`, `EP8/16`） | **`2,453.4 t/s`**（`C=64`，**`3.30–3.53×`** vs vLLM）、**`138.2 t/s`**（`C=1`，**`3.29×`**）、**真无损 1M 上下文**、**三级 HBM/RAM/SSD KV**、**14.76M（8 卡）/ 27.76M（16 卡）活跃 KV**、原生 OASP（[架构文档](docs/deepseek_v41_architecture.md)） |
| **`glm53-ascend/`** | **GLM-5.3 753B**（`GlmMoeDsaForCausalLM`） | 纯 Rust + Ascend C（零 `ggml`） | 8× 910B1（`DP1/2`, `TP4/8`, `EP8`） | 原生 FP16 Group-128 W4A16 MoE + IndexShare DSA + Layer-78 MTP `AclGraph`：**`48.63 t/s`**（`K=3` 字节无损）、**`765.3 t/s`**（`C=128`）、5K OASP **`10.97×` TTFT**（[架构文档](docs/glm53_architecture.md)） |
| **`mistral5-ascend/`** | **Mistral-5 / NemoChonk-Flash-422B-A24B** | 纯 Rust + Ascend C（零 `ggml`） | 8× 910B1/910B2（`TP8/EP8`） | 混合 Mamba2/GDP/MQA + 512 专家 MXFP4 MoE + MTP + 11 个共享 AIV 算子 + 7 项 `cann-bench-ops` 规格（`GDP 12.8 µs/L`、`MXFP4 反量化 630 GB/s`）（[算子文档](mistral5-ascend/cann-bench-ops/README.md)） |
| **`minimax_h3/`** | **MiniMax-H3 33B**（音视频联合生成） | 原生 C++ CANN 9.3（零 `ggml`） | 8× 910B1/910B2（`Ulysses SP=8`） | W8A8 FRACTAL_NZ + INT8 All-to-All + SolH3DWDHead + 32 kHz AudioVAE + `AclGraph`：**124 帧（5.17 s）1344×768 暖态端到端 `2.895 s`**（DiT `2.243 s`、DWD `550.5 ms`、Audio `101.3 ms`） |
| **`qwen_image21/`** | **Qwen-Image-2.1 / 2.1-Turbo**（1K & 2K 生图） | 原生 C++ CANN 9.3（零 `ggml`） | 8× 910B1/910B2（`Ulysses SP=8`） | W8A8 NZ + INT8 A2A + 8 卡并行条带 VAE（`76.2 ms`）+ `HcclBroadcast` 快载（`27.1 s`）：**1024×1024 Turbo 8 步 `0.534 s`（`49.8 ms/步`, `5.8×`）**，Base 40 步 **`2.163 s`**（`6.6×`） |
| **`qwen_asr/`** | **Qwen3-ASR-1.7B** + `libqwen_asr_api.so` | 原生 C++ CANN 9.3（零 `llama.cpp`） | 1×–8× 910B（线性 DP） | W8A8 NZ + 10 自研 AIV 算子 + `AclGraph`：**`214.7× RT`**（`B=14`，CER `0.38%`）、**`56.1× RT`**（`B=1`，`259 tok/s`，CER `0.26%`），8 卡线性扩展 **`~1,718× RT`**（[优化报告](docs/qwen_asr_tts_cann93_opt.md)） |
| **`qwen_tts/`** | **Qwen3-TTS-12Hz-1.7B** + `libqwen_tts_api.so` | 原生 C++ CANN 9.3（零 `llama.cpp`） | 1×–8× 910B（线性 DP） | W8A8 NZ + 零同步 15-Group CP + `CANN0` 神经声码器：**`86.8 fps`**（`B=1`）、**`331.7 fps`**（`B=8`，稳态 `497 fps`）、**`133.1 ms` 暖态流式 TTFA**（`RTF 0.246`，**`7.4×`** vs CPU）（[优化报告](docs/qwen_asr_tts_cann93_opt.md)） |

---

## 硬件实测数据

### 1. DeepSeek-V4.1-Flash — 1M 上下文、三级 KV（`HBM/RAM/SSD`）与活跃 RAM 稀疏聚合（8× Ascend 910B2，CANN 9.3.0）

全部结果在真实单机 8× Ascend 910B2（`64 GiB HBM × 8`、`2.0 TiB RAM`、`7.0 TB NVMe RAID-0`）上实测，全程开启 `HCCL_DETERMINISTIC=true`、零截断、0-bit 无损 BF16 KV：

| 验证里程碑 | 测试负载与配置 | 硬件实测结果 | 精度与一致性 |
| :--- | :--- | :--- | :--- |
| **无损 1M 上下文（`50f4a739b`）** | `768K` 冷 Prefill（`4% ALPHA`）与 APC（`65% BETA`），全量 `AclGraph` + DSpark `K=5` | `385.91 s`（`1,990 tok/s`）冷启动 · **`3.43 s`** APC（`768,000` 命中） | 精确召回，全 token `logprob = -0.00`，0 泄漏 |
| **无损 1M 上下文（`50f4a739b`）** | `1,000K` 增量 + APC（`4%` / `50%` / `90%` 针）+ 4 组边界填充（`0/26/30/34`） | **`4.26–4.48 s`** 1M APC（`999,936` 命中） | **7/7 精确命中**，`logprob = -0.00`，0 KV 泄漏 |
| **方案 B 硬件算子探针（`49f731d08`）** | `dsv41-ascend-smoke --ram-smla-probe`（`ratio ∈ {1,2}`, `ql ∈ {1..2048}`, `sl ∈ {256..2049}`） | **32 / 32 用例全部通过** | **`max_diff = 0.000000`**，`mismatches = 0`，`nans = 0` |
| **方案 B 强制全 RAM 压测（`49f731d08`）** | `DSV41_FORCE_RAM_LONG_KV=1`, `DSV41_ACTIVE_RAM_KV_GB=32`（`+12.57M` 活跃集群 tok） | `20.4K`（`1,882 tok/s`）、**`81.6K`**（`1,593 tok/s`）、`81.4K` APC **`1.65 s`** | `ALPHA`/`BETA` 精确召回（`min_lp = -0.0000`），`411` 块自动落盘，0 泄漏 |
| **HBM → RAM 自动溢出混合并发** | `DSV41_C1_BLOCKS=128`（`16.2K` HBM 上限），`37.5K` 单路溢出 + 3 路并发 `24K`（`72.1K` 总量） | `37.5K` 速率 **`2,107 tok/s`**，`37.4K` 混合 APC **`1.33 s`**，3 路并发零抢占 | HBM 与 RAM 区域针均精确召回（`min_lp = -0.0000`），0 泄漏 |
| **三级 KV 冷重启 NVMe 持久化（8× 910B2）** | `1 TB` L2 RAM + `2 TB` L3 NVMe（`/data/kv_cache_l3`），`36.3K` 冷写 → 自动落盘 → `l3_flush` → **彻底重启** → 查询 `BETA` | 冷跑 `8.24 s`（`4,403 tok/s`）→ 启动水合 `141` 块 `.kdn`（`tier="ssd"`）→ **透明回迁 `1.97 s`**（`36,096` 命中） | 精确输出 `'ASTRAL-4821-QUASAR'`（`min_lp = -0.0000`），`l3_ssd_kv.hits = 141`，晋升 `tier="hbm"`，0 泄漏 |
| **双机 16× 910B1 RoCE 集群（`cluster-throughput`）** | `DP2/TP8/EP16`，**`27.76M` 活跃集群 KV**（`14.55M` HBM + `13.21M` RAM），`768 GiB` L2 RAM + `2 TB` L3 SSD，**彻底重启** → `47.6K` `GAMMA`/`DELTA` | `47.6K` 冷跑 **`7.82 s`（`6,089 tok/s`）** → 水合 `526` 块 `.kdn` → **跨节点 SSD→RAM→DP1 HBM 自动回迁 `1.58 s`**（端到端 `3.62 s`，`47,616` 命中）· `:8088` 网关 **`0.31 s`** | 910B1 实机 **32/32** 探针 `max_diff = 0.000000`，精确召回 `'EMERALD-9041-VORTEX'`（`min_lp = -3.1e-5`）与 `'OBSIDIAN-5529-NOVA'`，`l3_ssd_kv.hits = 186`，0 泄漏 |

### 2. DeepSeek-V4.1-Flash 对比 `vLLM-Ascend` 与智能体全量基准（8× Ascend 910B1）

| 测试项（`8× Ascend 910B1`，100% 字节确定性，DSpark MTP） | **OminiX-Ascend 纯 Rust** | 对比基线 | 加速比 / 收益 |
| :--- | :---: | :---: | :---: |
| **`throughput` 共享前缀（`DP2/TP4/EP8`, `C=64`）** | **`2,453.4 t/s`**（`2,622.8` 暖态，TTFT `706.5 ms`） | vLLM-Ascend `744.0 t/s`（`1,257.8 ms`） | **`3.30×`**（`3.53×` 暖态） |
| **`perf` 共享前缀（`DP1/TP8/EP8`, `C=1` / `C=32`）** | **`138.2 t/s`**（`60.7 ms`） / **`1,468.0 t/s`** | vLLM-Ascend `42.0 t/s` / `499.1 t/s` | **`3.29×`** / **`2.94×`** |
| **冷前缀 `C=8`（`APC=0%`, `throughput` / `perf`）** | **`658.2 t/s`**（`144 ms`） / **`641.5 t/s`**（`135 ms`） | vLLM-Ascend `210.5` / `171.1 t/s` | **`3.13×`** / **`3.75×`** |
| **OASP KV 驱逐压测（`2 × 30.4K` + `8 × 22K` 冲刷）** | **TTFT `118.7 ms` · `99.43%` 保持 · `2.6 KB` 流量** | OpenAI HTTP `5,101.6 ms`（`0.0%` 命中，`412.9 KB`） | **`42.98×` TTFT · `8.62×` 回合 · `158.8×` 流量压缩** |
| **Terminal-Bench 2.1（`87` 题，`N=4`，`octos 2.1.0`，`low`）** | **原生 OASP v2：`53/87`（`60.92%`），`3h 40m`** | OpenAI HTTP：`49/87`（`56.32%`），`4h 20m` | **`+4.60 pp` · `1.18×` 提速 · `-36%` 输出 token** |
| **AlgoTune `algo20` & Frontier-CS `fcs20`（127 题全量）** | **均值 `3.882×`**（最高 `39.54×`）· **FCS `0.2248`** | OpenAI HTTP `2.678×` · `0.1765` | **`+44.9%` Algo20 · `+27.4%` FCS20 · `0` 报错**（[明细 CSV](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)） |

### 3. GLM-5.3 753B、Mistral-5 422B 与原生多模态引擎（8× / 1× Ascend 910B）

| 模型 / 引擎 | 硬件 | 实测性能 | 对比基线 | 加速比 / 说明 |
| :--- | :---: | :--- | :--- | :--- |
| **GLM-5.3 753B（`glm53-ascend`）** | 8× 910B1 | **`48.63 t/s`**（`perf` MTP `K=3` 字节无损）· **`765.3 t/s`**（`throughput C=128`）· 5K OASP **`253.7 ms` TTFT** | `K=0` `27.37 t/s` · 5K 冷启动 `2,783.7 ms` | **`1.78×`** MTP · **`10.97×` TTFT**（[报告](docs/glm53_architecture.md)） |
| **Mistral-5 422B（`mistral5-ascend`）** | 8× 910B1/B2 | 7 项原创 Ascend C 融合算子：`m5_gdp_step_packed` **`12.8 µs/层`**、`m5_mxfp4_dequant` **`44.2 µs`（`630 GB/s`）**、`m5_mxfp4_gemv` **`81.8 µs`** | 朴素 BF16 / 标量参考 | **`64.8×`** 反量化 · **`35.9×`** GEMV（[算子文档](mistral5-ascend/cann-bench-ops/README.md)） |
| **MiniMax-H3 33B（`minimax_h3`）** | 8× 910B1/B2 | **1344×768、124 帧（5.17 s）音视频：`2.895 s` 暖态端到端**（DiT `2.243 s`、DWD `550.5 ms`、Audio `101.3 ms`） | 单卡 / FP16 基线 | 零 `llama.cpp`/零 `ggml`，0 NaN/Inf |
| **Qwen-Image-2.1 / Turbo（`qwen_image21`）** | 8× 910B1/B2 | **1024×1024 Turbo 8 步：`0.534–0.545 s` 端到端（`49.8 ms/步`）** · **Base 40 步：`2.163 s`（`50.2 ms/步`）** · 并行 VAE `76.2 ms` | 初始基线（权重加载 `212 s` → `27.1 s`） | **`5.8×` Turbo / `6.6×` Base**，原生支持 2K |
| **Qwen3-ASR-1.7B（`qwen_asr`）** | 1× 910B1 | **`214.7× RT`**（`B=14`，`103.06 s` 音频 → `0.480 s`，CER `0.38%`）· **`56.1× RT`**（`B=1`，`259 tok/s`，CER `0.26%`） | 历史 F16 `12.1× RT` / A16W8 `19.0× RT` | **`17.7×`** vs F16 · 8 卡扩展 **`~1,718× RT`**（[报告](docs/qwen_asr_tts_cann93_opt.md)） |
| **Qwen3-TTS-12Hz-1.7B（`qwen_tts`）** | 1× 910B1 | **`86.8 fps`**（`B=1`）· **`331.7 fps`**（`B=8`，稳态 `497 fps`）· **`133.1 ms` 暖态流式 TTFA**（`CANN0`，`RTF 0.246`） | 历史 F16 `17.6 fps` / CPU 流式 `985 ms` TTFA | **`18.8×`** 吞吐 · **`7.4×`** TTFA（[报告](docs/qwen_asr_tts_cann93_opt.md)） |

---

## 仓库目录结构

```text
OminiX-Ascend/
├── Cargo.toml                     # 统一纯 Rust LLM Workspace（DS4F / GLM-5.3 / Mistral-5）
├── CMakeLists.txt                 # 极简原生 CMake（零 llama.cpp）
├── deepseek-v41-ascend/           # Rust: DeepSeek-V4.1-Flash（1M 三池 KV、LMKDN 三级缓存、方案 B 活跃 RAM、DSpark MTP、OASP）
│   ├── kernels/                   #   └── 17 个独立 Ascend C (dav-c220-vec) AIV 融合算子
│   ├── src/{ram_kv,tiered_kv}.rs  #   └── 方案 B 活跃稀疏聚合 RAM KV + LMKDN L2 RAM / L3 NVMe SSD 缓存
│   └── scripts/                   #   └── 服务控制脚本与 Harbor/Octos 智能体基准脚本
├── glm53-ascend/                  # Rust: GLM-5.3 753B（FP16 W4A16 MoE、IndexShare DSA、Layer-78 MTP AclGraph、OASP）
├── mistral5-ascend/               # Rust: Mistral-5 / NemoChonk-Flash-422B（Mamba2/GDP/MQA、MXFP4 MoE、cann-bench-ops）
├── minimax_h3/                    # C++:  MiniMax-H3 33B 音视频生成（8 卡 Ulysses SP=8、W8A8_NZ、SolH3DWDHead、AudioVAE；零 ggml）
├── qwen_image21/                  # C++:  Qwen-Image-2.1 / 2.1-Turbo（8 卡 Ulysses SP=8、并行条带 VAE、2K；零 ggml）
├── qwen_asr/                      # C++:  Qwen3-ASR-1.7B CLI + libqwen_asr_api.so（零 llama.cpp）
├── qwen_tts/                      # C++:  Qwen3-TTS-12Hz-1.7B CLI + libqwen_tts_api.so（零 llama.cpp）
├── qwen_common/                   # C++:  共享 CANN 9.3 基础库 + 10 个 dav-c220-vec ASR/TTS AIV 算子
├── third_party/                   # 极简第三方依赖（ggml 仅用于 ASR/TTS 读 GGUF、kissfft、miniaudio、nlohmann、stb）
├── media/                         # 架构总览图（OminiX_framework.png）
└── docs/                          # 架构文档、ADR-0001..0005 与智能体实测原始 CSV
```

---

## 快速开始

### 环境要求

- **硬件**：华为 Atlas 800T A2（Ascend 910B1 / 910B2，单卡 64 GiB HBM；DeepSeek-V4.1-Flash 推荐 `>= 512 GiB` 主机内存用于 CPU Engram 与 L2 RAM KV，配合 NVMe SSD 启用 L3 持久化）。
- **软件**：华为 CANN `9.3.0`（`ccec`、`ld.lld`、`libascendcl.so`、`libhccl.so`、`libopapi.so`）、Rust `1.85+`、CMake `>= 3.14`、C++17（`g++` + OpenMP）。
- **同级依赖仓库**：
  - **[OminiX-ai/ominix-aiv-kernels](https://github.com/OminiX-ai/ominix-aiv-kernels)** 放在 `../ominix-aiv-kernels`（或通过 `-DOMINIX_AIV_KERNELS_DIR=...` 指定）。
  - **LMKDN** 放在 `../LMKDN`（供 `deepseek-v41-ascend` 三级 KV 与统一 KV 目录使用）。

### 1. 一键构建全部原生引擎

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# 1. 拉取共享 Ascend C AIV 算子库到同级目录
git clone https://github.com/OminiX-ai/ominix-aiv-kernels ../ominix-aiv-kernels

# 2. 构建纯 Rust 统一 LLM Workspace（DeepSeek-V4.1-Flash、GLM-5.3 753B、Mistral-5 422B）
cargo test --lib --workspace
cargo build --release --workspace

# 3. 构建原生 C++ 多模态引擎（MiniMax-H3、Qwen-Image-2.1、Qwen3-ASR、Qwen3-TTS）
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### 2. 启动 DeepSeek-V4.1-Flash（1M 上下文 + 三级 HBM/RAM/SSD KV + 方案 B 活跃 RAM）

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
export DSV41_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214
export DSV41_MODE=throughput          # 单机 DP2/TP4/EP8，或双机 cluster-throughput (DP2/TP8/EP16)
export DSV41_NNODES=1
export DSV41_HOST=0.0.0.0
export DSV41_PORT=8000
export DSV41_MAX_MODEL_LEN=1048576    # 三池 SWA 环形 KV 解锁真无损 1M 上下文
export DSV41_MAX_SEQS_PER_DP=32
export DSV41_PRE_CAPTURE=1
export DSV41_SPEC_K=5
export DSV41_ZEROSYNC_MAX_T_EP=4096

# LMKDN 三级本地 KV 缓存（L1 HBM <-> L2 Host RAM <-> L3 NVMe SSD）
export DSV41_L2_RAM_GB=1024
export DSV41_L3_SSD_DIR=/data/kv_cache_l3
export DSV41_L3_SSD_GB=2048
export DSV41_L3_WRITE_POLICY=write_through
export DSV41_AUTO_TIER_SPILL=1

# 方案 B：活跃稀疏聚合主机内存 Long KV（额外扩展 +12.57M 活跃集群 tokens）
export DSV41_ACTIVE_RAM_KV_GB=32

export HCCL_DETERMINISTIC=true
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_WHITELIST_DISABLE=1

./target/release/dsv41-ascend-serve
```

内置硬件验证探针（`dsv41-ascend-smoke`）：

```bash
# 验证 1,048,576 长度下 QLI V3 / QSLI / SMLA / AclGraph 100% 召回
./target/release/dsv41-ascend-smoke --long-qli-probe

# 验证方案 B 活跃 RAM 稀疏聚合 vs 原生 HBM SMLA 字节级等价性（32/32 用例 max_diff=0.000000）
./target/release/dsv41-ascend-smoke --ram-smla-probe
```

### 3. 启动 GLM-5.3 753B 与 Mistral-5 422B

```bash
# GLM-5.3 753B（8× 910B1，perf 低延迟或 throughput 高并发，无损 MTP K=3）
HCCL_DETERMINISTIC=true ./target/release/glm53-ascend-serve \
  --model /data/models/GLM-5.3-W4A8 --mode perf --port 8000 --spec-k 3

# Mistral-5 / NemoChonk-Flash-422B（8× 910B1/910B2，MXFP4 MoE + MTP）
./target/release/mistral5-ascend-serve \
  --model-dir /data/models/NemoChonk-Flash-422B-A24B-Preview \
  --host 0.0.0.0 --port 8055 --devices 0,1,2,3,4,5,6,7 --mtp --max-batch 32
```

### 4. 运行原生 C++ 多模态引擎（MiniMax-H3、Qwen-Image-2.1、Qwen3-ASR、Qwen3-TTS）

```bash
# Qwen3-ASR-1.7B（单条或批处理 --batch_size 14，CANN 9.3 W8A8 NZ）
OMP_NUM_THREADS=16 ./build/bin/qwen_asr \
  --model_dir /data/models/qwen3_asr_gguf \
  --audio_dir ./wavs --batch_size 14 --cann93 --threads 16

# Qwen3-TTS-12Hz-1.7B 低延迟流式合成（CANN0 声码器，暖态 TTFA ~133 ms）
TALKER_CANN93_FAST=1 TALKER_CP_ZERO_SYNC=1 ./build/bin/qwen_tts \
  -m /data/models/qwen3_tts_gguf --mode xvec --n_gpu_layers 1 --n_threads 16 \
  -r qwen_tts/data/ref_audios/ellen_ref_24k.wav \
  -t "你好，欢迎使用 OminiX-Ascend 原生语音合成引擎。" \
  --target_lang Chinese --stream --first_chunk 4 --chunk_frames 16 --overlap_frames 16 \
  -o out_stream.wav
```

---

## 相关文档

- **[DeepSeek-V4.1-Flash 纯 Rust 架构设计详解](docs/deepseek_v41_architecture.md)** · **[Crate 使用说明](deepseek-v41-ascend/README.md)**
- **[GLM-5.3 753B 纯 Rust 架构与全量实测](docs/glm53_architecture.md)** · **[Crate 使用说明](glm53-ascend/README.md)**
- **[Mistral-5 Flash `cann-bench-ops` 算子规格套件](mistral5-ascend/cann-bench-ops/README.md)**
- **[Qwen3-ASR & Qwen3-TTS CANN 9.3 优化与流式 TTFA 报告](docs/qwen_asr_tts_cann93_opt.md)**
- **[127 任务三阶段编码智能体完整评测报告 & 原始 CSV](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)**
- **[GAAC 统一智能体基准测试方案](docs/gaac_agent_benchmark_proposal.md)**
- **架构决策记录（ADRs）：** [ADR-0001](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) · [ADR-0002](docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) · [ADR-0003](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) · [ADR-0004](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md) · [ADR-0005](docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md)
- **[性能基准总览](docs/benchmarks.md)** · **[CANN 优化记录](LLM_CANN_OPTIMIZATIONS.md)** · **[共享 AIV 算子库（`ominix-aiv-kernels`）](https://github.com/OminiX-ai/ominix-aiv-kernels)**
