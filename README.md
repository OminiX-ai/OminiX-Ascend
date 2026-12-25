# OminiX-Ascend

OminiX-Ascend 是 [OminiX](https://github.com/OminiX-ai) 框架在华为 Ascend NPU（Atlas 800T A2 / Ascend 910B1）上的统一多模态 AI 推理仓库，已整合**纯 Rust 大语言模型 Workspace** 与 **原生 C++ 多模态引擎**，并统一共享独立轻量算子库 **[OminiX-ai/ominix-aiv-kernels](https://github.com/OminiX-ai/ominix-aiv-kernels)**（28 个 `dav-c220-vec` Ascend C 通用融合 AIV 算子，单 ELF 同时提供纯 C99/CMake 与零依赖 Rust 绑定，跨 7 个模型家族复用 36 处热路径算子调用，均零 Python / 零 PyTorch 运行时依赖）：

## 项目定位与引擎矩阵

- **共享 AIV 算子底座（[OminiX-ai/ominix-aiv-kernels](https://github.com/OminiX-ai/ominix-aiv-kernels)）**：将 RMSNorm/LayerNorm+INT8 量化、SwiGLU/Clamped ReLU²/GELU/AdaLN/GateRes、MXFP4 反量化与融合 GEMV、Causal Conv1D+SiLU、MoE TopK Gather/Scatter/Reduce、CastF32+ArgMax、Euler Step 与 INT8 Ulysses SP 通信打包解包等 **28 个通用 Ascend C 算子** 抽离为独立单 ELF 仓库；CMake（`OminiX::aiv_kernels`）与 Cargo（`ominix-aiv-kernels`）直接消费，避免跨语言源码重复维护。
- **纯 Rust + Ascend C 统一 LLM Workspace（根目录 `Cargo.toml`，零 Python、零 `llama.cpp`、零 `ggml`）**：
  - **`deepseek-v41-ascend/`（DeepSeek-V4.1-Flash）**：8× Ascend 910B1 原生 CANN 9.3 引擎（W4A8 MoE + DSpark MTP + CPU Engram + LMKDN L2 RAM KV + 原生 OASP 优先级调度与 HBM Pin），100% 字节级确定性推理，详见 **[DeepSeek-V4.1-Flash 架构文档](docs/deepseek_v41_architecture.md)**。
  - **`glm53-ascend/`（GLM-5.3 753B `GlmMoeDsaForCausalLM`）**：8× Ascend 910B1 原生 CANN 9.3 引擎，全链路原生 **FP16 Group-128 W4A16 MoE + FP16 `FRACTAL_NZ` 路由**、Absorbed MLA + 21 层 IndexShare DSA、右对齐定长 `AclGraph` Layer 78 递归 MTP（单用户 **`48.63 tok/s`**、`128/128` 字节级无损，高并发 **`765.3 tok/s`**）及原生 OASP（5K 智能体上下文 **`10.97×` TTFT 加速**），详见 **[GLM-5.3 753B 架构与实测文档](docs/glm53_architecture.md)**。
  - **`mistral5-ascend/`（Mistral-5 / NemoChonk-Flash-422B-A24B）**：8× Ascend 910B1 原生 CANN 9.3 引擎，支持混合 Mamba2/GDP/MQA + 512-Expert MXFP4 MoE、GroupedMatmulV4 + 11 个共享 `ominix-aiv-kernels` 融合算子与 `cann-bench-ops` 算子规格。
- **C++ 原生 CANN 9.3 多模态视频与图像引擎（`minimax_h3/`、`qwen_image21/`，零 `llama.cpp`、零 `ggml`）**：
  - **`minimax_h3/`（MiniMax-H3 33B 音视频生成）**：单进程 8 卡 HCCL Ulysses `SP=8` W8A8 FRACTAL_NZ + INT8 All-to-All + Sol-Attn + AclGraph 原生引擎（50L 1344×768 2-step DiT **`4.335 s` / `28.6 fps`**，10 个 AIV 算子接入 `ominix-aiv-kernels`，仅链接 `libascendcl` + `libhccl`）。
  - **`qwen_image21/`（Qwen-Image-2.1 / 2.1-Turbo 图像生成）**：8 卡 Ulysses `SP=8` W8A8 FRACTAL_NZ + 8× 并行条带 VAE + AclGraph 原生引擎（1024×1024 8 步 Turbo 稳态 **`61.3 ms/step`**，6 个 AIV 算子接入 `ominix-aiv-kernels`，仅链接 `libascendcl` + `libhccl`）。
- **C++ 原生 CANN 9.3 语音引擎（`qwen_asr/`、`qwen_tts/`、`qwen_common/`，零 `llama.cpp`）**：直调 CANN 9.3 W8A8 Fractal-NZ、共享 `ominix-aiv-kernels`（4 处热路径接入）与零同步 `AclGraph`（仅用 `third_party/ggml` 加载 `.gguf` 权重及 TTS 前处理编码器），面向 Ascend 910B 提供 Qwen3-ASR-1.7B（单卡 **`214.7× RT`**）与 Qwen3-TTS-12Hz-1.7B（单卡 **`86.8 fps`** 单路 / **`331.7 fps`** 8路批处理 / **`133 ms` TTFA** 低延迟流式合成），详见 **[Qwen3-ASR & Qwen3-TTS CANN 9.3 优化文档](docs/qwen_asr_tts_cann93_opt.md)**。
- **彻底去 `llama.cpp` 说明**：本仓库 `main` 分支已完全移除历史 `llama.cpp` 遗留代码，全部 7 套引擎平级排列在仓库根目录；旧版 `llama.cpp` / `ggml-cann` / `ominix_diffusion` / `qwen_image_edit` 归档保留在 `legacy-llamacpp` 分支。

### 仓库目录结构

```text
OminiX-Ascend/
├── Cargo.toml                  # 统一 Rust Workspace（DS4F / GLM-5.3 / Mistral-5）
├── CMakeLists.txt              # 极简原生 CMake（零 llama.cpp）
├── deepseek-v41-ascend/        # Rust: DeepSeek-V4.1-Flash（零 llama.cpp / 零 ggml）
├── glm53-ascend/               # Rust: GLM-5.3 753B（零 llama.cpp / 零 ggml）
├── mistral5-ascend/            # Rust: Mistral-5 / NemoChonk-Flash-422B（零 llama.cpp / 零 ggml）
├── minimax_h3/                 # C++:  MiniMax-H3 33B 音视频生成（零 llama.cpp / 零 ggml）
├── qwen_image21/               # C++:  Qwen-Image-2.1 / Turbo（零 llama.cpp / 零 ggml）
├── qwen_asr/                   # C++:  Qwen3-ASR-1.7B + libqwen_asr_api.so（零 llama.cpp）
├── qwen_tts/                   # C++:  Qwen3-TTS-12Hz-1.7B + libqwen_tts_api.so（零 llama.cpp）
├── qwen_common/                # C++:  qwen_base（零 ggml）+ qwen_common（ASR/TTS 辅助）
└── third_party/                # 仅保留 ggml（供 ASR/TTS 读 gguf）及 kissfft/miniaudio/nlohmann/stb
```

### 快速构建（共享 `ominix-aiv-kernels`）

```bash
# 1. 拉取共享 AIV 算子库到同级目录（或指定 -DOMINIX_AIV_KERNELS_DIR=...）
git clone https://github.com/OminiX-ai/ominix-aiv-kernels ../ominix-aiv-kernels

# 2. 构建纯 Rust 统一 LLM Workspace（DeepSeek-V4.1 / GLM-5.3 / Mistral-5）
cargo test --lib --workspace
cargo build --release --workspace

# 3. 构建原生 C++ 多模态引擎（MiniMax-H3 / Qwen-Image-2.1 / Qwen3-TTS / Qwen3-ASR）
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## 架构概览

![OminiX 框架图](media/OminiX_framework.png)

OminiX 通过 **Analyzer → Planner → GGUF Converter → C++ Model Design → Validator** 流水线完成模型转换与部署，并通过 Reflector/Debug Loop 对编译错误和数值不匹配问题进行迭代自纠正。

## Model Zoo

OminiX 框架支持多种模态的模型推理：

| 模态 | 支持的模型 |
|------|-----------|
| **LLM（大语言模型）** | **DeepSeek-V4.1-Flash**、**GLM-5.3 753B (`GlmMoeDsaForCausalLM`)**、**Mistral-5 / NemoChonk-Flash-422B-A24B**（统一根 `Cargo.toml` 纯 Rust + CANN 9.3 引擎，共享 `ominix-aiv-kernels`，零 Python / 零 `llama.cpp`） |
| **图像生成** | **Qwen-Image-2.1 / 2.1-Turbo**（8 卡 Ulysses `SP=8` + AclGraph + 共享 `ominix-aiv-kernels` 原生引擎）、Qwen Image 2512、SD1.5、SD2.1、SDXL、SD3、Flux2.2 |
| **视频生成 & 世界模型** | **MiniMax-H3 33B**（8 卡 Ulysses `SP=8` W8A8_NZ + INT8 A2A + Sol-Attn + 共享 `ominix-aiv-kernels` 原生引擎）、Wan2.2、Cosmos |
| **VLM & VLA（视觉语言/动作模型）** | Moxin-VLA、OpenVLA、Qwen-VL、Vote、Pi-0.5、AntVLA |
| **语音识别与合成 (ASR / TTS)** | Qwen3-ASR-1.7B、Qwen3-TTS-12Hz-1.7B（原生 CANN 9.3 零 `llama.cpp` 引擎 + 10 个自研 Ascend C AIV 算子）；Whisper、GPT-SoVITS、Fun-ASR |

## 性能测试

详细的性能测试数据请查看 **[Benchmarks](docs/benchmarks.md)**，以下是部分数据：

| 模型 | Our framework | 对比方案 | 加速比 |
|------|---------------|----------|--------|
| **GLM-5.3 753B (8×910B1, `perf` MTP K=3, Byte-Exact)** | **48.63 t/s** (`acc=3.05`, `1.78x` vs K=0 `27.37 t/s`; 12K 稀疏 `22.9–48+ t/s`) | 同机 K=0 (`27.37 t/s`) / 未优化 MTP (`25.55 t/s`) | **1.78x** (`1.90x` vs 初版 MTP) ([报告](docs/glm53_architecture.md)) |
| **GLM-5.3 753B (8×910B1, HTTP `C=64` / `C=128` + 原生 OASP)** | **`623.2 t/s`** (`perf C=64`) · **`765.3 t/s`** (`throughput C=128`, 共享 OASP `698.9 t/s`) · 5K OASP **`TTFT 253.7 ms`** | 5K 冷启动 `TTFT 2,783.7 ms` | **10.97x TTFT** · 4/4 长上下文大海捞针通过 ([报告](docs/glm53_architecture.md)) |
| **DeepSeek-V4.1-Flash (8×910B1, C=64 throughput, Byte-Exact)** | **2,453.4 t/s** (`2,622.8` warmed) | vLLM-Ascend 744.0 t/s | **3.30x** (`3.53x`) |
| **DeepSeek-V4.1-Flash (8×910B1, C=1 perf Shared, Byte-Exact)** | **138.2 t/s** (`126.2` Cold) | vLLM-Ascend 42.0 t/s | **3.29x** |
| **DeepSeek-V4.1-Flash (原生 OASP 长上下文 KV 驱逐压测, `30.4K` tok)** | **TTFT `118.7 ms` · 缓存保持 `99.43%` · 回合 `672 ms`** | `ominix-api` OpenAI HTTP `5,101.6 ms` TTFT (`0.0%` 命中) | **42.98x TTFT / 8.62x 回合** (`158.8x` 低流量) |
| **DeepSeek-V4.1-Flash (`octos` Agent C=16, Native OASP vs OpenAI)** | **16/16 PASS · `79.5 s` (`51.5 s` med, `12.08 t/m`, `717.5 t/s`, `90.3%` hit)** | `ominix-api` OpenAI HTTP `98.7 s` (`66.0 s` med, `9.72 t/m`, `664.7 t/s`, `88.8%` hit) | **1.24x wall / 1.28x med** (`+7.9%` tok/s) |
| **DeepSeek-V4.1-Flash (Terminal-Bench 2.1 87 题全量 A/B, `N=4`, `low`)** | **原生 OASP: `51/87` (`58.6%`, `3h 24m`, `181.0 s` med; 洁净 80 题 `51/80` `63.8%`)** | `ominix-api` OpenAI HTTP `49/87` (`56.3%`, `4h 20m`, `335.7 s` med; 洁净 `47/80` `58.8%`) | **`+5.0 pp` 洁净通过率 · `1.63x` 中位提速** ([CSV](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)) |
| **DeepSeek-V4.1-Flash (Full 3-Stage Agent Suite, 127 trials, OASP)** | **TB2.1 50–51/87 · Algo20 2.658x · FCS20 23.33** | 15h 15m, `92.6M` prompt tok (`88.9%` cached), `0` backend errors | [详细报告 & CSV](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md) |
| **Qwen3-ASR-1.7B (1×910B1, CANN 9.3, Zero-`llama.cpp`)** | **`214.7× RT`** (`B=14`, CER `0.38%`) · **`56.1× RT`** (`B=1`, `259 tok/s`, CER `0.26%`) | 历史原生 F16 `12.1× RT` / A16W8 `19.0× RT` | **17.7x** (`11.3x` vs A16W8) ([报告](docs/qwen_asr_tts_cann93_opt.md)) |
| **Qwen3-TTS-12Hz-1.7B (1×910B1, CANN 9.3, Zero-`llama.cpp`)** | **`86.8 fps`** (`B=1`) · **`331.7 fps`** (`B=8`, 稳态 `497 fps`) · **`133.1 ms` TTFA** (`CANN0` 流式, `RTF 0.246`) | 历史原生 F16 `17.6 fps` / A16W8 `36.6 fps` / CPU 流式 `985 ms` TTFA | **9.1x–18.8x** 吞吐 · **7.4x** TTFA ([报告](docs/qwen_asr_tts_cann93_opt.md)) |
| Deepseek OCR 2 | **33 t/s** | Torch-npu 5 t/s | 6.6x |
| Qwen3-8B | **42 t/s** | Torch-npu 28 t/s | 1.5x |
| Qwen3.5-9B | **28 t/s** | Torch-npu 8.9 t/s | 3.1x |
| Llama2-7B | **50 t/s** | vllm-ascend 31 t/s | 1.6x |

### DeepSeek-V4.1-Flash 8× Ascend 910B1 详细对比 (`OminiX-Ascend Pure Rust` vs `vLLM-Ascend`)

硬件平台：华为 Atlas 800T A2（`8× Ascend 910B1 64 GiB HBM` + `192-core Kunpeng-920` + `1.5 TiB RAM`），模型：`DeepSeek-V4.1-Flash-1017-w4a8`（`492.49 GiB` = `303.65 GiB` NPU W4A8/W8A8/BF16 + `188.84 GiB` CPU INT8+E8M0 Engram），双引擎均开启 DSpark MTP 投机采样与前缀缓存（APC）。纯 Rust 引擎 **v6** 集成 **16 个活跃自研 bit-exact Ascend C (`dav-c220-vec`) 融合 AIV 算子**（含单趟 `kv_norm+RoPE+scatter` `5.85–12.24×` 与 `mhc_post+collapse+norm(+i8)` `3.30–5.65×`）、`aux_stream` **100% 隐藏全部 80 次 `mhc_pre_sinkhorn_v2`**、ZeroSync 后缀 Prefill（`t_ep <= 2048` 消除 40 次主机同步）与 1 步投机校验合并、自适应 `spec_k`（`b_dp <= 16: K=5`, `<= 24: K=4`, `> 24: K=3`）、**30s 内极速冷启动**（8 卡权重 `18.6–23.8s`，引擎就绪 `26.6–30.0s`，含 40 张 `AclGraph` 完整服启 `39s`）、默认开启 `HCCL_DETERMINISTIC=true` 确保 **100% 字节级确定性推理**（重复运行、DSpark `K=5 == K=0` 无损投机采样、跨拓扑 APC 冷/热缓存全链路字节一致）、零 Python、零 PyTorch、零 Docker。详细实现架构见 **[DeepSeek-V4.1-Flash 架构文档](docs/deepseek_v41_architecture.md)**、**[ADR-0001](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)**、**[ADR-0002](docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md)**、**[ADR-0003](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md)**、**[ADR-0004](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md)** 与 **[ADR-0005 长上下文 QSLI 修复、无损 KV 抢占与 127 任务全套智能体实测](docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md)**。

#### 1. `throughput` 模式（`DP2 / TP4 / EP8`，共享前缀 `~2,956` tokens，`max_tokens=256`，`effort=20`，100% Byte-Identical）

| 并发 (C) | vLLM 聚合吞吐 (tok/s) | **OminiX Rust v6 聚合吞吐 (tok/s)** | **加速比** | vLLM 单用户 p50 (tok/s) | **OminiX 单用户 p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 | **113.11** | **2.62x** | 46.60 | **116.16** | 444.1 ms | **67.8 ms** |
| **C=4** | 170.61 | **353.23** | **2.07x** | 50.29 | **101.98** | 522.0 ms | **176.6 ms** |
| **C=8** | 318.35 | **597.33** | **1.88x** | 52.73 | **93.08** | 644.4 ms | **195.3 ms** |
| **C=16** | 587.31 | **1,005.76** | **1.71x** | 48.40 | **77.08** | 516.2 ms | **296.1 ms** |
| **C=32** | 1,083.28 | **1,598.57** | **1.48x** | 43.36 | **58.00** | 567.0 ms | **412.1 ms** |
| **C=48** | — | **2,114.57** | — | — | **53.36** | — | **409.6 ms** |
| **C=64** | 744.04 | **2,453.42** (`2,622.78` warmed) | **3.30x** (`3.53x`) | 27.77 | **46.96** (`48.16`) | 1,257.8 ms | **706.5 ms** |

#### 2. `perf` 模式（`DP1 / TP8 / EP8`，共享前缀 `~2,956` tokens，`max_tokens=256`，`effort=20`，100% Byte-Identical）

| 并发 (C) | vLLM 聚合吞吐 (tok/s) | **OminiX Rust v6 聚合吞吐 (tok/s)** | **加速比** | vLLM 单用户 p50 (tok/s) | **OminiX 单用户 p50 (tok/s)** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 | **138.20** | **3.29x** | 45.08 | **142.33** | 414.8 ms | **60.7 ms** |
| **C=4** | 164.46 | **346.29** | **2.11x** | 49.68 | **101.63** | 809.2 ms | **167.4 ms** |
| **C=8** | 220.25 | **585.19** | **2.66x** | 49.97 | **86.97** | 3,656.9 ms | **219.0 ms** |
| **C=16** | 631.09 | **1,047.99** | **1.66x** | 50.49 | **75.52** | 863.7 ms | **320.3 ms** |
| **C=24** | — | **1,301.33** | — | — | **65.97** | — | **300.5 ms** |
| **C=32** | 499.11 | **1,467.96** | **2.94x** | 36.74 | **54.72** | 3,279.3 ms | **517.5 ms** |

#### 3. 冷前缀测试（`APC = 0%`，`max_tokens=256`，`effort=20`，100% Byte-Identical）

| 模式与并发 | vLLM 聚合吞吐 (tok/s) | **OminiX Rust v6 聚合吞吐 (tok/s)** | **加速比** | vLLM TTFT p50 | **OminiX TTFT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`throughput` Cold `C=1`** | 45.27 | **124.38** | **2.75x** | 439.1 ms | **49.8 ms** |
| **`throughput` Cold `C=8`** | 210.46 | **658.15** | **3.13x** | 2,019.3 ms | **144.0 ms** |
| **`perf` Cold `C=1`** | 48.09 | **126.20** | **2.62x** | 409.1 ms | **59.6 ms** |
| **`perf` Cold `C=8`** | 171.13 | **641.46** | **3.75x** | 6,202.0 ms | **135.1 ms** |

#### 4. 原生引擎级 OASP vs. `ominix-api` OpenAI Chat Completions 对比测试

`dsv41-ascend-serve` 原生实现 `/v1/oasp/{warm,pin,unpin,chat,kv/stats}`（物理 HBM KV 块 Pin 保护、零解码 Prefill Warmup、双跳 Delta 续传与 DeepSeek-V4.1 交错 `reasoning_content` 保留）。

**(a) 真实长上下文多租户 KV 驱逐压测（`2 × 30.4K` tokens 智能体 × 4 轮，`tool_wait` 期间 `8 × 22K` 后台 KV 冲刷，严格对齐 `effort=low`, `temp=0.0`）**

复现脚本见 [deepseek-v41-ascend/scripts/bench_oasp_kv_pressure.py](deepseek-v41-ascend/scripts/bench_oasp_kv_pressure.py)，原始 JSON 见 [oasp_kv_pressure_30k_ab.json](docs/benchmarks/octos_ab/oasp_kv_pressure_30k_ab.json)：

| `ominix-api` 接口 (`:8088`) | 恢复轮 TTFT (p50 / mean) | 恢复轮总耗时 (mean) | KV 缓存保持率 | 恢复轮请求流量 | 加速比 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| OpenAI HTTP `/v1/chat/completions` | `5,092.5 ms` / `5,101.6 ms` | `5,792.2 ms` | `0.00%`（被后台冲刷驱逐） | `412.9 KB` | baseline |
| **原生 OASP WS `/v1/oasp/ws` + HBM Pin** | **`118.5 ms` / `118.7 ms`** | **`672.0 ms`** | **`99.43%`**（每 DP `238` 块物理锁存） | **`2.6 KB`** | **`42.98x` TTFT · `8.62x` 回合 · `158.8x` 流量压缩** |

**(b) 真实 `octos 2.1.0` 多并发扫描（`C=1, 4, 8, 16`，严格对齐 `effort=low`）**

复现脚本见 [deepseek-v41-ascend/scripts/bench_octos.py](deepseek-v41-ascend/scripts/bench_octos.py)，原始 JSON 见 [docs/benchmarks/octos_ab/](docs/benchmarks/octos_ab/)：

| 推理引擎 & 模式 | `ominix-api` 接口 (`:8088`) | 并发 | 通过率 | 总耗时 (Wall) | 单任务中位 | 吞吐 (tasks/min) | 聚合输出 (tok/s) | 命中率 (Client / APC) | 说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **OminiX Pure-Rust v6** | **原生 OASP WS `/v1/oasp/ws`** | **`C=1`** | **8/8** | **222.45 s** | **25.34 s** | **2.16** | **139.7** | **90.6% / 97.87%** | 100% 通过（OpenAI `C=1`: 7/8, 1×300s 超时, `24.82 s` 中位） |
| **OminiX Pure-Rust v6** | **原生 OASP WS `/v1/oasp/ws`** | **`C=4`** | **8/8** | **70.60 s** | **34.25 s** | **6.80** | **377.8** | **89.9% / 97.62%** | **`1.36x` 耗时 / `+12.6%` tok/s** vs 对齐 OpenAI (`95.80 s`, `335.5 t/s`) |
| **OminiX Pure-Rust v6** | **原生 OASP WS `/v1/oasp/ws` (warm / cold)** | **`C=8`** | **8/8** | **68.50 / 67.59 s** | **41.38 / 46.72 s** | **7.01 / 7.10** | **444.7 / 425.4** | **90.6% / 97.74%** | **`1.85x` vs vLLM OASP** · 无驱逐下与对齐 OpenAI (`58.7–66.6 s`) 持平且 `-89%` 流量 |
| **OminiX Pure-Rust v6** | **原生 OASP WS `/v1/oasp/ws` (`16` 并发)** | **`C=16`** | **16/16** | **79.47 s** | **51.52 s** | **12.08** | **717.5** | **90.3% / 97.52%** | **`1.24x` 耗时 · `1.28x` 中位 · `+7.9%` tok/s · 最低命中 `86.7%`** |
| OminiX Pure-Rust v6 | OpenAI HTTP `/v1/chat/completions` (对齐 `low`) | `C=16` | 16/16 | 98.72 s | 66.00 s | 9.72 | 664.7 | 88.8% / 97.62% | KV 竞争导致单任务命中跌至 `76.0%`（`155` vs `141` 次调用） |
| OminiX Pure-Rust v6 | OpenAI HTTP `/v1/chat/completions` (默认 CLI) | `C=8` | 8/8 | 115.74 s | 60.59 s | 4.15 | 410.4 | 85.4% / 97.60% | `octos` 在非官方 OpenAI URL 剥离 `reasoning_effort` 回退至 `high` |
| vLLM-Ascend (`throughput`) | OASP WS `/v1/oasp/ws` (`effort=low`) | `C=8` | 8/8 | 125.08 s | 65.52 s | 3.84 | 246.5 | — / 85.4% | vLLM `effort=low` baseline |

**(c) 全量 87 题 Terminal-Bench 2.1 对比（`N=4`，`octos 2.1.0`，严格对齐 `effort=low`，同机同服连续 A/B）**

完整逐任务 CSV：[tb21_native_oasp_low_20261209.csv](docs/benchmarks/tb21_native_oasp_low_20261209.csv) · [tb21_openai_matched_low_20261209.csv](docs/benchmarks/tb21_openai_matched_low_20261209.csv)，完整审计见 [AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)：

| 配置（`8× Ascend 910B1`, `N=4`, `effort=low`） | 通过率（全量 87 / 洁净 80 题） | 总耗时 (Wall) | Agent 中位耗时（全量 / 洁净 80） | 总调用数 / 输出 token | 解码速率 (med) | 超时 / 服务端错误 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **原生 OASP WS `/v1/oasp/ws` + HBM Pin** | **`51/87` (`58.6%`) / `51/80` (`63.8%`)** | **`3h 23m 53s`** | **`181.0 s` / `165.3 s`** | **`1,835` / `2.04M`** | **`107.4 t/s`** | **`9` / `0`** |
| `ominix-api` OpenAI HTTP (对齐 `low`) | `49/87` (`56.3%`) / `47/80` (`58.8%`) | `4h 19m 57s` | `335.7 s` / `270.0 s` | `2,321` / `3.31M` | `100.3 t/s` | `17` / `0`（1 apt） |
| 2026-12-07 非原生 OASP 基线 | `50/87` (`57.5%`) / — | `4h 30m 51s` | `357.8 s` / — | `2,126` / `2.66M` | `92.2 t/s` | `15` / `0` |

*注：原生 OASP 引擎内保留 DeepSeek-V4.1 交错 `reasoning_content`（`Δprompt/prev_out = 1.03` vs OpenAI `0.18`），在洁净 80 题配对子集中实现 **`+5.0 pp` 通过率、`1.63×` 中位提速、`-17%` 调用与 `-31%` 输出 token**；本次长跑同时暴露并随即修复了 2 个边界问题：引擎侧 `select_target_dp` 容量优先 DP 路由消除双 60K+ 上下文同 DP 驱逐乒乓，同时引擎保持 100% 官方 DeepSeek 模板并返回标准 `400 context_length_exceeded`（映射至 `oasp-sdk v0.1.1` `-32015`），由 `octos`（PR #4174）在客户端完成 `reasoning_content` 预算估算与 `CompactAndRetry` 压缩恢复。*

#### 5. 全套三阶段编码智能体长时基准测试（`octos 2.1.0` + `octoscode 0.4.0-rc.1`，OASP，`EFFORT=low`，100% Byte-Exact）

完整逐任务明细与原始导出 CSV 见 **[Agent Full-Suite Reference Report](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)**（[TB2.1 CSV](docs/benchmarks/tb21_low_20261207.csv) · [Algo20 CSV](docs/benchmarks/algo20_low_20261207.csv) · [FCS20 CSV](docs/benchmarks/fcs20_low_20261207.csv)）：

| 阶段 | 基准套件 | 完成数 | 并发 | 总耗时 | 核心指标 | LLM 调用 | 总输入 / 缓存命中率 | 后端错误 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **1/3** | **Terminal-Bench 2.1** | 87 / 87 | `N=4` | `4h 30m 51s` | **`50/87` (`57.47%`)**，mean `0.575` | 2,126 | `46.90M` / `82.8%` | **0** |
| **2/3** | **AlgoTune `algo20`** | 20 / 20 | `N=1` | `6h 26m 24s` | **Mean `2.658x`**（clipped HMean **`1.229x`**，GMean **`1.552x`**，最高 **`21.57x`**） | 974 | `31.94M` / `97.8%` | **0** |
| **3/3** | **Frontier-CS `fcs20`** | 20 / 20 | `N=2` | `4h 17m 42s` | **Mean `0.2333` (`23.33/100`)**，`11/20` 非零（最高 `0.603`） | 593 | `13.81M` / `89.0%` | **0** |
| **合计** | **全套三阶段** | **127 / 127** | — | **`15h 15m 12s`** | 服务端零重启、`18.69M` 计算 tokens、`98.97%` APC 块命中、`3.423 tok/step` DSpark 接受、`14` 次无损 KV 抢占 | **3,693** | **`92.65M` / `88.9%`** | **0** |

#### 6. 自研 Ascend C (`dav-c220-vec`) 融合 AIV 算子与 ARM64 NEON 算子一览

[deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp](deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp) 内置 **17 个自研独立 Ascend C (`dav-c220-vec`) AIV 算子**（**16 个生产热路径激活** + 1 个 bit-exact Cube-vs-AIV 对比留存算子），编译期经 `ccec` + `ld.lld` 打包内嵌为 ELF，在 `AclGraph` 内通过 `aclrtLaunchKernelWithHostArgs` 零 workspace 启动，单步消除 **~1,300+ 次 NPU 算子发射**；主机侧配合 Kunpeng-920 显式 **ARM64 NEON** 算子实现 188.84 GiB CPU Engram 零停顿 bit-exact 反量化（详见 [架构文档 §4.2](docs/deepseek_v41_architecture.md) 与 [ADR-0001](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)–[ADR-0004](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md)）：

| # | 算子名称 | 适用路径 / 作用 | 融合发射缩减 | 硬件精度 | 910B1 实测加速 | 状态 |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: |
| 1 | `dsv41_fused_router` | Target `AllToAllV` 大块 Prefill (`t_ep > 2048`) Top-6 路由 | `400 -> 40` | `id_mis=0`, `cos=1.0000000` | **`16.61×`** | 生产激活 |
| 2 | `dsv41_fused_router_pack_ep8_i8` | Target ZeroSync EP8 `AllGather` 前：路由 + 64B 对齐 INT8 打包 | `440 -> 40` | **100% bit-exact** | **`7.38×`** (#2+#3 联合) | 生产激活 |
| 3 | `dsv41_fused_unpack_mask_i8` | Target ZeroSync EP8 `AllGather` 后：解包 + 本地专家掩码 | `400 -> 40` | **100% bit-exact** | *(同 #2 联合)* | 生产激活 |
| 4 | `dsv41_fused_router_pack_ep8_bf16` | DSpark ZeroSync EP8 `AllGather` 前：`E=128, K=3` 路由 + BF16 打包 | `33 -> 3` | **100% bit-exact** | `dsv41-op-test` 通过 | 生产激活 |
| 5 | `dsv41_fused_unpack_mask_bf16` | DSpark ZeroSync EP8 `AllGather` 后：解包 + 本地 16 专家掩码 | `24 -> 3` | **100% bit-exact** | `dsv41-op-test` 通过 | 生产激活 |
| 6 | `dsv41_fused_rms_norm_bf16_i8` | FFN 单趟 UB 驻留 RMSNorm 同时输出 `y_bf16` 与 `(y_i8, y_sc)` | `80 -> 40` | `max=0`, `max_sc_d=0.0` | **`2.42×`** | 生产激活 |
| 7 | `dsv41_fused_engram_gate` | Engram 层 `1, 14` 门控融合（替代仅限 950 的 `aclnnEngramGate`） | `62 -> 2` | `cos=1.0`, `max_abs=0.0` | **`6.90×`** | 生产激活 |
| 8 | `dsv41_fused_mhc_collapse` | Eager / 独立 4 流 mHC 延迟折叠（`cast+mul+reduce_sum+cast`） | `4 -> 1` | `cos=1.0`, `max_abs=0.0` | **`3.40×–3.64×`** | 生产激活 |
| 9 | `dsv41_fused_clipped_swiglu_quant_i8` | 40 层 W8A8 共享专家 `clipped_swiglu(10.0) + dynamic_quant(I8)` | `80 -> 40` | **`0 / 110,592` 差异** | **`3.25×`**（`1.96×` vs CANN） | 生产激活 |
| 10 | `dsv41_fused_qli_prep` | 8 层 QLI 索引预处理：交错 RoPE + `WholeReduceMax` I8 量化 + `pad64` | `80–112 -> 8` | `sc=0`, `iw=0`, `max_iq=1` | **`5.29×`** | 生产激活 |
| 11 | `dsv41_fused_c2_pool_norm` | C2 压缩层 `2, 8, 14`：carry 合并 + 精确 IEEE `sigmoid` 池化 + RMSNorm | `42 -> 3` | **`0 / 24,576` BF16 差异** | **`8.59×`** | 生产激活 |
| 12 | `dsv41_fused_cast_f32_argmax` | Target 词表并行 LM Head：`BF16 -> F32` 转换 + 本地 Top-1 argmax | `2 -> 1` | **`exact=true`** | **`7.15×`** | 生产激活 |
| 13 | `dsv41_fused_markov_local_argmax` | DSpark 5 步 Markov 投机头：消除全部 `[B, V]` F32 HBM 中间流量 | `30 -> 5` | **`exact=true`** | **`7.63×`** | 生产激活 |
| 14 | `dsv41_fused_engram_gate_quarot` | `cast + QuaRot[32×32] + engram_gate` 单趟融合（Cube vs AIV 研究） | `33 -> 1` | **`0 / 983,040` 差异** | `0.29×` vs AIC Cube | 留存 *(Cube 更快)* |
| 15 | `dsv41_fused_kv_norm_rope_scatter` | Target (`40L`) + DSpark (`3L`) 单趟 `RMSNorm + RoPE + 分页 KV Scatter` | `120 -> 40` | **`0` bit 差异** | **`5.85×–12.24×`** | 生产激活 |
| 16 | `dsv41_fused_mhc_collapse_norm` | Layer 0、Engram 后 L1/L14 及 DSpark 边界 `mhc_collapse + RMSNorm` | `5 -> 1` | **100% bit-exact** | 边界折叠归一化融合 | 生产激活 |
| 17 | `dsv41_fused_mhc_post_collapse_norm` | `mhc_post + collapse(next_pre) + RMSNorm (+ I8)`，支撑 80× `mhc_pre` 全隐藏 | 80×/步融合 | **`0/0/0` 差异** | **`3.30×–5.65×`** | 生产激活 |
| *CPU* | `dequant_engram_row_256` | Kunpeng-920 192 核 ARM64 NEON INT8+E8M0 → BF16（[engram.rs](deepseek-v41-ascend/src/engram.rs)） | 16-lane NEON + `prfm` | **100% bit-exact** | `188.84 GiB` 零停顿 | 生产激活 |

### GLM-5.3 (753B) 8× Ascend 910B1 纯 Rust + Ascend C 引擎实测 (`glm53-ascend/`)

硬件平台：华为 Atlas 800T A2（`8× Ascend 910B1 64 GiB HBM` + `192-core Kunpeng-920`，CANN `9.3.0`），模型：**GLM-5.3 满血 753B**（`GlmMoeDsaForCausalLM`，`372.30 GiB`，78 目标层 + Layer 78 递归 MTP，256 专家/top-8，Absorbed MLA + 21 层 IndexShare DSA）。纯 Rust 引擎内置 **13 个自研 `dav-c220-vec` Ascend C 融合 AIV 算子**、全链路原生 **FP16 Group-128 W4A16 MoE (`aclnnGroupedMatmulV5`) + FP16 `FRACTAL_NZ` 路由**（`-20%` GMM2、`2.0–3.7×` 路由提速、`-236 MiB/卡` HBM）、后归一化 Layer 78 MTP 对齐与**右对齐定长 `CapturedMtpGraph`**（全并发 `B=1..64` 零 Eager 回退）、多请求合批 Prefill 与双 DP 并行 OASP 预热锁存。完整技术架构与全量评测数据见 **[GLM-5.3 753B 架构与实测文档](docs/glm53_architecture.md)**。

| 测试项（8× Ascend 910B1，`HCCL_DETERMINISTIC=true`） | `perf` (`DP1/TP8/EP8`, `92.9K` KV) | `throughput` (`DP2/TP4/EP8`, `111.1K` 集群 KV) | 备注 |
| :--- | :---: | :---: | :--- |
| **单用户 `K=0` / `MTP K=3` (`glm53-parity-check`, 128/128 Byte-Exact)** | `27.37` → **`48.63 tok/s`** (`1.78×`, `acc=3.05`) | `17.72` → **`45.92 tok/s`** (**`2.59×`**, `acc=3.49`) | `K=0` 重复确定性 & `K=3/K=4 == K=0` 全通过 |
| **长上下文稀疏 `AclGraph` (`S=512 / 4K / 12K`, `q=1`)** | `38.06 / 40.66 / 43.72 ms` (`26.3 / 24.6 / 22.9 t/s`) | `56.32 / 60.34 / 63.61 ms` (`2` 路并发) | `820–12,584` tok 大海捞针 **4/4 PASS**（`1,845 t/s` prefill） |
| **HTTP 冷前缀吞吐（`C=1 / 16 / 32 / 64 / 128`, `max_tokens=128`）** | `38.6 / 233.5 / 377.6 / 623.2 / —` tok/s | `33.7 / 224.8 / 363.2 / 602.7` / **`765.3` tok/s** | `perf C=1` 单用户 `40.1 t/s` (`TTFT 154.5 ms`) |
| **HTTP 共享 OASP (`720t`, `88.9%` 命中, `C=1 / 32 / 64 / 128`)** | **`42.7`** (单用户) / `313.4 / 480.2 / —` tok/s | `34.1` / **`358.2` / `556.4` / `698.9` tok/s** | `DP2` 在 `C>=32` 领先 `+14%–16%`，双 DP 50/50 均衡 |
| **HTTP 重型智能体 OASP (`4,596t`, `97.5%` 命中, `C=1 / 16 / 32`)** | **`43.7 t/s`** (`TTFT 248.2 ms`) / `187.1 / 279.3 t/s` | `29.1 t/s` / **`190.3` / `304.1 t/s`** | 5K 原生 OASP `/v1/oasp/chat` **`10.97×` TTFT 提速** (`2,783.7→253.7 ms`) |

### Qwen3-ASR & Qwen3-TTS 原生 CANN 9.3 引擎详细实测（Zero-`llama.cpp`）

硬件平台：单卡 Ascend 910B1（`64 GiB HBM`，CANN `9.3.0`，支持 8 卡纯数据并行线性扩展）。全部 4 个生产产物（`qwen_asr`、`libqwen_asr_api.so`、`qwen_tts`、`libqwen_tts_api.so`）已彻底移除 `llama.cpp`（零 `libllama` / `llama.h`），集成 **10 个自研 `dav-c220-vec` Ascend C AIV 融合算子**（[qwen_aiv_kernels.cpp](qwen_common/ascend_kernels/qwen_aiv_kernels.cpp)）、W8A8 Fractal-NZ `aclnnQuantMatmulWeightNz`（含原生 F16 bias 融合）、零同步 15-Group CP `AclGraph`、批处理 `AudioEncoderCann` 与多路并发 TTS 解码，并通过 `ggml-cann` `aclnnRmsNorm` 4D `rstd` 修复解锁 **`CANN0` 神经声码器（比 16 核 CPU 快 `12–15×`）**。完整技术细节与调优分析见 **[Qwen3-ASR & Qwen3-TTS CANN 9.3 优化报告](docs/qwen_asr_tts_cann93_opt.md)**。

#### 1. Qwen3-ASR-1.7B（14 条实测音频 / `103.06 s`，13 条标注 / 785 字）

| 模式（单卡 Ascend 910B1） | 总耗时 | 单卡实时倍率 (`×RT`) | 对比历史 F16 / A16W8 | CER | 8 卡纯 DP 线性扩展 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 历史原生 F16 (`B=1`, CANN 8.5) | `8.71 s` (`7.95 s` 暖) | `12.1× RT` | baseline | `0.13%` | `~97× RT` |
| 历史原生 A16W8 (`B=1`, CANN 8.5) | `5.77 s` (`5.08 s` 暖) | `19.0× RT` | `1.57x` | `0.13%` | `~152× RT` |
| **原生 CANN 9.3 `B=1`（W8A8 NZ + 10 AIV）** | **`1.72 s`** (`3.86 ms/tok`) | **`56.1× RT`** (`259 tok/s`) | **`4.6×` / `3.0×`** | **`0.26%` (`2/785`)** | **`~449× RT`** |
| **原生 CANN 9.3 `B=8`（批处理编解码 + AclGraph）** | **`0.642 s`** | **`160.5× RT`** | **`13.3×` / `8.4×`** | **`0.38%` (`3/785`)** | **`~1,284× RT`** |
| **原生 CANN 9.3 `B=14`（全量单波次端到端）** | **`0.480 s`** (`RTF 0.00466`) | **`214.7× RT`** | **`17.7×` / `11.3×`** | **`0.38%` (`3/785`)** | **`~1,718× RT`** |

#### 2. Qwen3-TTS-12Hz-1.7B 吞吐与低延迟流式 TTFA（15 RVQ 组，24 kHz，全量 Qwen3-ASR 回环验证）

| 模式（单卡 Ascend 910B1，`--seed 42`） | 吞吐 / 帧率 | 单步 / 声码器耗时 | 暖态 TTFA / 端到端 RTF | 对比历史基线 | 8 卡线性扩展 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 历史原生 F16 (`xvec B=1`) | `17.6 fps` (`1.41× RT`) | — | 非流式 | baseline | `~141 fps` |
| 历史最优 A16W8 + CP Graph (`xvec B=1`) | `35.9–36.6 fps` | — | 非流式 | `2.08x` | `~293 fps` |
| **原生 CANN 9.3 `xvec B=1`（W8A8 NZ + 零同步 CP）** | **`86.8 fps`** (稳态 `94.1 fps`) | Talker `3.43 ms` + CP `7.20 ms` | 非流式 | **`4.9×` F16 / `2.4×` A16W8** | **`~694 fps`** |
| **原生 CANN 9.3 `xvec B=4`（4 路独立并发）** | **`188.6 fps`** (稳态 `285 fps`) | Talker `4.86 ms` + CP `9.18 ms` | 4/4 回环 ASR 通过 | **`10.7×` F16 / `5.2×` A16W8** | **`~1,509 fps`** |
| **原生 CANN 9.3 `xvec B=8`（8 路独立并发, ZH/EN）** | **`331.7 / 306.3 fps`** (稳态 **`497 fps`**) | Talker `5.31 ms` + CP `10.80 ms` | 21/21 回环 ASR 无串音 | **`18.8×` F16 / `9.1×` A16W8** | **`~2,654 fps`** (稳态 `~3,976`) |
| **Tier-4 低延迟流式 (`CANN0`, `first_chunk=4`, ZH/EN)** | `86.8 fps` Talker+CP | 首块声码器 **`48.1 / 52.2 ms`** | **TTFA `133.1 / 133.3 ms`** · **`RTF 0.246`** (`4.07× RT`) | **`7.4×` TTFA** vs CPU 流式 (`985 ms`) | 独立单卡低延迟 |
| **Tier-4 低延迟流式 (`CANN0`, `first_chunk=8`, 默认)** | `86.8 fps` Talker+CP | 首块声码器 **`70.5 / 70.8 ms`** | **TTFA `196.9–200.3 ms`** · **`RTF 0.258`** (`3.88× RT`) | **9/9 音频 ASR 逐字回环通过** | 支持 C11 `qwen_tts_synthesize_stream` |

## CANN 后端

CANN（Compute Architecture for Neural Networks）后端是 OminiX-Ascend 的核心组件，位于 `ggml/src/ggml-cann/`：

- **支持的数据类型**：FP16、Q8_0、Q4_0
- **支持的硬件**：Ascend 910B、Ascend 310P
- **关键特性**：
  - 基于 ACLNN 的高性能算子实现
  - 异步流执行与设备内存池管理
  - 权重 NZ 格式转换优化
  - CPU + NPU 混合推理

## 快速开始

### 环境要求

- **GLM-5.3 753B & DeepSeek-V4.1-Flash 纯 Rust 引擎（`glm53-ascend/`、`deepseek-v41-ascend/`）**：
  - 华为 Atlas 800T A2（8× Ascend 910B1 64 GiB HBM；DeepSeek-V4.1-Flash 另需 `>= 512 GiB` 主机内存用于 CPU Engram）
  - Huawei CANN `9.3.0`（含 `ccec`、`ld.lld`、`libascendcl.so`、`libhccl.so`、`libopapi_transformer.so`）
  - Rust `1.85+`（`cargo`）与 `g++`（提供 `ccec` 所需 C++ 标准库头文件）
- **Qwen3-ASR / Qwen3-TTS 原生 CANN 9.3 引擎（`qwen_asr/`、`qwen_tts/`，零 `llama.cpp`）**：
  - 华为 Ascend 910B（支持单卡及多卡纯 DP 水平扩展）
  - Huawei CANN `9.3.0`、CMake >= 3.14、C++17 + OpenMP（10 个 `dav-c220-vec` AIV 算子已以 ELF 头文件形式内置，可选通过 `compile_kernels.sh` 重新编译）
- **C++ `ggml-cann` / `llama.cpp` 多模态引擎（LLM / SD）**：
  - 华为 Ascend NPU 硬件（Atlas 300T A2 / Atlas 300I Duo / Atlas 800T A2）
  - CANN Toolkit（8.x / 9.x 版本）
  - CMake >= 3.14、C++ 编译器（支持 C++17）

### 编译构建

一条命令统一编译 LLM、SD、ASR、TTS 全部模块：

```bash
# 设置 CANN 环境变量（根据实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 统一编译（LLM + SD + 原生 ASR/TTS）
cmake -B build -DGGML_CANN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
```

编译产物：

| 二进制文件 / 动态库 | 功能 |
|-----------|------|
| `build/bin/llama-cli` | LLM 交互式推理 |
| `build/bin/llama-bench` | LLM 性能基准测试 |
| `build/bin/llama-server` | LLM HTTP 服务 |
| `build/bin/ominix-diffusion-cli` | SD 图像生成 |
| `build/bin/ominix-diffusion-server` | SD HTTP 服务 |
| `build/bin/qwen_asr` / `libqwen_asr_api.so` | Qwen3-ASR 原生语音识别 CLI & C11 ABI（零 `llama.cpp`） |
| `build/bin/qwen_tts` / `libqwen_tts_api.so` | Qwen3-TTS 原生语音合成 CLI & 流式 C11 ABI（零 `llama.cpp`） |

### 运行推理

#### GLM-5.3 (753B) 8×910B1 纯 Rust 推理服务（零 Python，不依赖 `llama.cpp`/`ggml`）

```bash
cd glm53-ascend
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common"
export HCCL_DETERMINISTIC=true

cargo test --lib && cargo build --release
./target/release/glm53-op-test

# 全量 8 卡正确性、MTP K=3==K=0 字节无损与 12K 长上下文大海捞针校验
export GLM53_MODEL_DIR=/path/to/GLM-5.3-W4A8
./target/release/glm53-parity-check --model "$GLM53_MODEL_DIR" --mode perf --spec-k 3 --long-ctx 8192

# 启动 OpenAI + 原生 OASP HTTP 服务（perf 低延迟 或 throughput 高并发 DP2）
./target/release/glm53-ascend-serve --model "$GLM53_MODEL_DIR" --mode perf --port 8000 --spec-k 3
./target/release/glm53-bench --addr 127.0.0.1:8000 --shared --sys-repeat 120 --concurrencies 1,4,8,16,32
```

#### DeepSeek-V4.1-Flash 8×910B1 纯 Rust 推理服务（零 Python，不依赖 `llama.cpp`/`ggml`）

```bash
cd deepseek-v41-ascend
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"

cargo test  --release --lib
cargo build --release --bin dsv41-ascend-serve --bin dsv41-bench --bin dsv41-parity-check

# 100% 字节级确定性 + DSpark K5==K0 校验（参考金标内置于 assets/golden_vllm_ref.json）
export DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
export HCCL_DETERMINISTIC=true
./target/release/dsv41-parity-check "$DSV41_MODEL_DIR" throughput --byte-exact

# 启动 throughput (DP2/TP4/EP8) 或切换至 perf (DP1/TP8/EP8)（自动探测 CANN 与网卡/IP）
./scripts/ominix-ascend-ctl.sh start throughput
./scripts/ominix-ascend-ctl.sh switch perf
```

#### LLM 推理

```bash
# 基础推理（全部层卸载到 NPU）
./build/bin/llama-cli \
  -m <model>.gguf \
  -ngl 99 \
  -p "你好，请介绍一下你自己。"

# 推荐配置：Flash Attention + 算子融合
GGML_CANN_OPERATOR_FUSION=on \
./build/bin/llama-cli \
  -m <model>.gguf \
  -ngl 99 -fa 1 \
  -p "你好，请介绍一下你自己。"

# 性能基准测试
GGML_CANN_OPERATOR_FUSION=on \
./build/bin/llama-bench \
  -m <model>.gguf \
  -ngl 99 -fa 1

# HTTP 服务
./build/bin/llama-server \
  -m <model>.gguf \
  -ngl 99 \
  --host 0.0.0.0 --port 8080
```

#### SD 图像生成

```bash
# 基础生图（1024x1024）
GGML_CANN_ACL_GRAPH=1 GGML_CANN_QUANT_BF16=on \
./build/bin/ominix-diffusion-cli \
  --diffusion-model <diffusion_model>.gguf \
  --vae <vae_model>.safetensors \
  --llm <llm_model>.gguf \
  -p "a lovely cat" \
  --cfg-scale 2.5 \
  --steps 20 \
  --sampling-method euler \
  -H 1024 -W 1024 \
  -o output.png

# 推荐配置：启用 diffusion flash attention + VAE 直接卷积
GGML_CANN_ACL_GRAPH=1 GGML_CANN_QUANT_BF16=on \
./build/bin/ominix-diffusion-cli \
  --diffusion-model <diffusion_model>.gguf \
  --vae <vae_model>.safetensors \
  --llm <llm_model>.gguf \
  -p "a lovely cat" \
  --cfg-scale 2.5 \
  --steps 20 \
  --sampling-method euler \
  --diffusion-fa \
  --flow-shift 3 \
  --vae-conv-direct \
  -H 1024 -W 1024 \
  -o output.png
```

#### Qwen3-ASR 语音识别 & Qwen3-TTS 流式语音合成（原生 CANN 9.3，零 `llama.cpp`）

```bash
# Qwen3-ASR（单条或批处理 --batch_size 14，支持 CANN 9.3 W8A8 NZ + 自研 AIV 算子）
OMP_NUM_THREADS=16 ./build/bin/qwen_asr \
  --model_dir <qwen3_asr_gguf_dir> \
  --audio_dir <wav_dir> --batch_size 14 --cann93 --threads 16

# Qwen3-TTS 低延迟流式合成（CANN0 声码器，暖态 TTFA ~133 ms，RTF 0.25）
TALKER_CANN93_FAST=1 TALKER_CP_ZERO_SYNC=1 ./build/bin/qwen_tts \
  -m <qwen3_tts_gguf_dir> --mode xvec --n_gpu_layers 1 --n_threads 16 \
  -r qwen_tts/data/ref_audios/ellen_ref_24k.wav \
  -t "Hello, welcome to the voice synthesis system on Ascend." \
  --target_lang English --stream --first_chunk 4 --chunk_frames 16 --overlap_frames 16 \
  -o out_stream.wav
```

完整架构、10 个自研 Ascend C AIV 算子、C ABI (`libqwen_asr_api.so` / `libqwen_tts_api.so`) 与端到端回环评测见 **[docs/qwen_asr_tts_cann93_opt.md](docs/qwen_asr_tts_cann93_opt.md)**。

### 环境变量参考

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `GGML_CANN_ACL_GRAPH` | `off` | ACL Graph 模式。SD 推理需设为 `1` |
| `GGML_CANN_QUANT_BF16` | `off` | 量化矩阵乘法使用 BF16。SD 推理需设为 `on` 防止 NaN |
| `GGML_CANN_OPERATOR_FUSION` | `off` | ADD+RMS_NORM 算子融合。LLM 推理建议开启 |

### 验证测试结果

| 硬件 / CANN | 模块 | 模型 | 关键指标 |
|------|------|------|----------|
| 8× Ascend 910B1 · CANN 9.3 | LLM | GLM-5.3 753B (`glm53-ascend`, Zero-`llama.cpp`) | **`48.63 tok/s`** (`perf` MTP K=3, 128/128 无损) · **`765.3 tok/s`** (`throughput C=128`) · 5K OASP **`10.97×` TTFT** |
| 1× Ascend 910B1 · CANN 9.3 | ASR | Qwen3-ASR-1.7B (W8A8 NZ, Zero-`llama.cpp`) | **`214.7× RT`** (`B=14`, 103.06s 音频 → `0.480 s`, CER `0.38%`)；`B=1` **`56.1× RT`** (`259 tok/s`, CER `0.26%`) |
| 1× Ascend 910B1 · CANN 9.3 | TTS | Qwen3-TTS-12Hz-1.7B (W8A8 NZ, Zero-`llama.cpp`) | **`86.8 fps`** (`B=1`) · **`331.7 fps`** (`B=8`, 稳态 `497 fps`) · **`133.1 ms` 暖态 TTFA** (`CANN0` 流式, `RTF 0.246`) |
| 1× Ascend 910B2 · CANN 8.5 | LLM | Qwen3-8B-Q8_0 | Prompt 245.4 t/s, Generation 42.5 t/s |
| 1× Ascend 910B2 · CANN 8.5 | SD | Qwen-Image-Q8_0 (1024x1024) | 20步采样 32.04s (1.59s/it), NaN 检查全部通过 |

更多 CANN 后端优化细节请参考 [LLM_CANN_OPTIMIZATIONS.md](LLM_CANN_OPTIMIZATIONS.md)。

## 目录结构

```
OminiX-Ascend/
├── glm53-ascend/               # GLM-5.3 (753B) 8×910B1 纯 Rust + Ascend C 推理引擎（零 Python / 零 ggml）
│   ├── assets/                 #   ├── 官方对齐 GLM-5.3 Jinja2 聊天模板
│   ├── build.rs                #   ├── 编译期自动调用 ccec + ld.lld 构建 dav-c220-vec AIV ELF
│   ├── kernels/                #   ├── 13 个自研 Ascend C 融合 AIV 算子（FP16/BF16 MoE/MLA/QLI/MTP/K13）
│   ├── src/cann/               #   ├── CANN 9.3.0 C FFI / AclGraph / 双 Arena / Fractal-NZ / AIV ELF 加载
│   ├── src/model.rs            #   ├── 78 层 Absorbed MLA + 21 层 IndexShare DSA + FP16 MoE + Layer 78 MTP AclGraph
│   ├── src/scheduler.rs        #   ├── 多请求合批 Chunked Prefill + 128t APC + 双 DP 并行 OASP 调度器
│   ├── src/server.rs           #   ├── OpenAI SSE/Tool-Call + 原生 OASP (/v1/oasp/*) Axum HTTP 服务
│   └── scripts/                #   └── glm53-ctl.sh 服务启停脚本
├── deepseek-v41-ascend/        # DeepSeek-V4.1-Flash 8×910B1 纯 Rust + Ascend C 推理引擎（零 Python / 零 ggml）
│   ├── assets/                 #   ├── 聊天模板与 golden_vllm_ref.json 字节级对齐金标
│   ├── build.rs                #   ├── 编译期自动调用 ccec + ld.lld 构建 dav-c220-vec AIV ELF
│   ├── kernels/                #   ├── 16 个活跃自研 bit-exact Ascend C 融合 AIV 算子（mHC/KV/Router/QLI/Engram）
│   ├── src/cann/               #   ├── CANN 9.3.0 C FFI / AclGraph / 双 Arena / Fractal-NZ / AIV ELF 加载
│   ├── src/model.rs            #   ├── 40层 Sparse MLA + QLI + mHC-4 + 融合 W4A8 EP8 MoE + NUMA 绑核
│   ├── src/dspark.rs           #   ├── 3层 DSpark MTP + 自适应 K=5/4/3 Markov 零同步 AclGraph
│   ├── src/engram.rs           #   ├── 192核并行 CPU Engram + 显式 ARM64 NEON/prfm/MADV_HUGEPAGE
│   └── scripts/                #   └── ominix-ascend-ctl.sh 裸机控制脚本 & bench-agent-suite.sh 3 阶段智能体评测脚本
├── ggml/                       # 统一 ggml 后端（C++ LLM + SD + ASR + TTS 共享）
│   └── src/ggml-cann/          #   └── CANN 后端实现（核心）
├── src/                        # llama.cpp 核心库
│   └── models/                 #   └── 50+ 种模型架构实现
├── include/                    # 公共头文件
│   ├── llama.h                 #   └── LLM API
│   └── stable-diffusion.h      #   └── SD API
├── tools/                      # C++ 应用工具
│   ├── cli/                    #   └── llama-cli 命令行推理
│   ├── server/                 #   └── llama-server REST API
│   ├── quantize/               #   └── 模型量化工具
│   ├── ominix_diffusion/       #   └── SD 图像生成模块（cli / server）
│   ├── qwen_image_edit/        #   └── Qwen-Image 图像编辑模块
│   ├── qwen_asr/               #   ├── Qwen3-ASR 原生 CANN 9.3 语音识别 + C11 ABI（零 llama.cpp）
│   ├── qwen_tts/               #   ├── Qwen3-TTS 原生 CANN 9.3 流式/批处理语音合成 + C11 ABI（零 llama.cpp）
│   └── qwen_common/            #   └── ASR/TTS 共享模块（含 10 个 dav-c220-vec Ascend C AIV 融合算子）
├── examples/                   # 示例应用
│   └── diffusion/              #   └── Dream LLM diffusion 示例
├── gguf-py/                    # Python GGUF 文件操作库
├── docs/                       # 文档与评测基准
│   ├── glm53_architecture.md   #   ├── GLM-5.3 (753B) 纯 Rust 8×910B1 架构设计、算子表与全量实测
│   ├── adr/                    #   ├── ADR-0001 ~ ADR-0005（DS4F 架构与优化决策记录）
│   ├── benchmarks/             #   ├── 127 任务三阶段编码智能体完整报告与原始 CSV
│   ├── qwen_asr_tts_cann93_opt.md # ├── Qwen3-ASR & Qwen3-TTS CANN 9.3 优化与流式 TTFA 完整报告
│   └── backend/CANN.md         #   └── ggml-cann 后端详细文档
└── .devops/                    # Docker 配置
    └── cann.Dockerfile         #   └── CANN 构建镜像
```

## 相关文档

- **[GLM-5.3 (753B) 纯 Rust 8×910B1 架构设计与全量实测](docs/glm53_architecture.md)**（[`glm53-ascend/README.md`](glm53-ascend/README.md)）
- **[OminiX-ds4f-ascend 独立仓库](https://github.com/OminiX-ai/OminiX-ds4f-ascend)**（面向 DeepSeek-V4.1-Flash 8×910B1 的精简独立仓库，与 Apple Silicon `OminiX-ds4f-cluster` 对齐）
- **[DeepSeek-V4.1-Flash 纯 Rust 8×910B1 架构设计详解](docs/deepseek_v41_architecture.md)**
- **[Qwen3-ASR & Qwen3-TTS 原生 CANN 9.3 优化与流式 TTFA 报告](docs/qwen_asr_tts_cann93_opt.md)**
- **[127 任务三阶段编码智能体完整评测报告 & 原始 CSV](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)**
- **架构决策记录（ADRs）：** [ADR-0001](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md) · [ADR-0002](docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md) · [ADR-0003](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md) · [ADR-0004](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md) · [ADR-0005](docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md)
- **[deepseek-v41-ascend Crate 使用说明](deepseek-v41-ascend/README.md)**
- [CANN 后端详细指南](docs/backend/CANN.md)
- [构建文档](docs/build.md)
- [多模态支持](docs/multimodal.md)
- [模型量化指南](tools/quantize/README.md)

## 许可证

本项目基于 MIT 许可证开源。
