# OminiX-Ascend 性能对比

## DeepSeek-V4.1-Flash（8× Ascend 910B1 Atlas 800T A2，Pure-Rust CANN 9.3，100% Byte-Exact）

> 完整 127 任务三阶段编码智能体基准报告与原始逐任务 CSV 见 **[AGENT_FULL_SUITE_RESULTS.md](benchmarks/AGENT_FULL_SUITE_RESULTS.md)**（[TB2.1](benchmarks/tb21_low_20261207.csv) · [Algo20](benchmarks/algo20_low_20261207.csv) · [FCS20](benchmarks/fcs20_low_20261207.csv)）。

### 推理吞吐与延迟（vs `vLLM-Ascend`，均开启 DSpark MTP + APC）

| 模式 / 场景 | `vLLM-Ascend` | **OminiX-Ascend Pure-Rust v6** | **加速比** | **TTFT p50** |
| :--- | :---: | :---: | :---: | :---: |
| `throughput` Shared `C=1` | 43.09 tok/s | **113.11 tok/s** | **2.62×** | **67.8 ms** |
| `throughput` Shared `C=8` | 318.35 tok/s | **597.33 tok/s** | **1.88×** | **195.3 ms** |
| `throughput` Shared `C=32` | 1,083.28 tok/s | **1,598.57 tok/s** | **1.48×** | **412.1 ms** |
| `throughput` Shared `C=64` | 744.04 tok/s | **2,453.42 tok/s** (`2,622.78` warmed) | **3.30×** (`3.53×`) | **706.5 ms** |
| `perf` Shared `C=1` | 42.00 tok/s | **138.20 tok/s** | **3.29×** | **60.7 ms** |
| `perf` Shared `C=32` | 499.11 tok/s | **1,467.96 tok/s** | **2.94×** | **517.5 ms** |
| `throughput` Cold `C=1` / `C=8` | 45.27 / 210.46 tok/s | **124.38 / 658.15 tok/s** | **2.75× / 3.13×** | **49.8 / 144.0 ms** |
| `perf` Cold `C=1` / `C=8` | 48.09 / 171.13 tok/s | **126.20 / 641.46 tok/s** | **2.62× / 3.75×** | **59.6 / 135.1 ms** |
| `30.4K`-tok Agents KV 驱逐压测 (`tool_wait`, 对齐 `low`) | OpenAI HTTP `5,101.6 ms` TTFT (`0.0%` hit) | **原生 OASP + HBM Pin `118.7 ms` TTFT (`99.43%` hit)** | **`42.98×` TTFT / `8.62×` 回合** | **`118.5 ms`** |
| `octos` 2.1.0 Coding Agent `C=8` (原生 OASP WS) | vLLM OASP 125.08 s (`246.5 t/s`) | **67.59–68.50 s (`444.7 t/s`, `90.6%` hit)** | **`1.85×` wall / `1.80×` tok/s** | — |

### 原生引擎级 `ominix-api` OASP WebSocket vs. OpenAI Chat Completions 对比

原始 JSON 见 [benchmarks/octos_ab/](benchmarks/octos_ab/)，复现脚本见 [bench_oasp_kv_pressure.py](../deepseek-v41-ascend/scripts/bench_oasp_kv_pressure.py) 与 [bench_octos.py](../deepseek-v41-ascend/scripts/bench_octos.py)：

| 场景 / 引擎 | `ominix-api` 端点 (`:8088`) | 核心延迟 / 耗时 | 缓存保持 / 命中 | 请求流量 | 结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **KV 驱逐压测 (`2×30.4K` tok, 对齐 `low`)** | OpenAI HTTP `/v1/chat/completions` | TTFT `5,101.6 ms` · 回合 `5,792.2 ms` | `0.00%` | `412.9 KB` | 后台 `8×22K` 冲刷驱逐全部空闲 KV |
| **KV 驱逐压测 (`2×30.4K` tok, 对齐 `low`)** | **原生 OASP WS `/v1/oasp/ws` + HBM Pin** | **TTFT `118.7 ms` · 回合 `672.0 ms`** | **`99.43%`** (`238` 块/DP) | **`2.6 KB`** | **`42.98×` TTFT · `8.62×` 回合 · `158.8×` 低流量** |
| `octos 2.1.0` `C=8` (OminiX v6, 无驱逐) | **原生 OASP WS `/v1/oasp/ws` (warm/cold)** | **68.50 s (`444.7 t/s`) / 67.59 s (`69` calls)** | **90.6% / 97.74% APC** | **~264 KB** | **`1.85×` vs vLLM OASP · `+4.0%` tok/s & `-89%` 流量 vs 对齐 OpenAI** |
| `octos 2.1.0` `C=8` (OminiX v6, 无驱逐) | OpenAI HTTP `/v1/chat/completions` (对齐 `low`) | 66.57 s (`427.8 t/s`, `76` calls) | 89.2% / 97.52% APC | 1,960 KB | 无驱逐单机回环吞吐接近（`1.71×` 慢于默认 CLI `115.74 s`） |
| `octos 2.1.0` `C=8` (`vLLM-Ascend`) | OASP WS `/v1/oasp/ws` (`effort=low`) | 125.08 s (`246.5 t/s`) | — / 85.4% APC | incremental | vLLM `effort=low` baseline（OpenAI `240.17 s` 受 `octos` 剥离 effort + `t5` 超时影响） |

### 全套三阶段编码智能体测试（127 Tasks，`15h 15m` 零故障，OASP，`EFFORT=low`）

| 阶段 | 套件 | Trials | 耗时 | 成绩 | 后端错误 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| 1/3 | **Terminal-Bench 2.1** (`N=4`) | 87/87 | `4h 30m 51s` | **`50/87` (`57.47%`)**, mean `0.575` | **0** |
| 2/3 | **AlgoTune `algo20`** (`N=1`) | 20/20 | `6h 26m 24s` | **Mean `2.658x`** (clipped HMean **`1.229x`**, GMean **`1.552x`**, max **`21.57x`**) | **0** |
| 3/3 | **Frontier-CS `fcs20`** (`N=2`) | 20/20 | `4h 17m 42s` | **Mean `0.2333` (`23.33/100`)**, `11/20` non-zero (max `0.603`) | **0** |

## DeepSeek OCR 2

| 模型 | Backend | 速度 |
|------|---------|------|
| Deepseek OCR 2 | Ours | **33 t/s** |
| Deepseek OCR 2 | Torch-npu | 5 t/s |

## Qwen3 & Qwen3.5

Qwen3.5 为新模型，torch-npu 支持不太好，因此加速比更高。

| 模型 | Torch-npu | Our framework |
|------|-----------|---------------|
| Qwen3-8B | 28 t/s | **42 t/s** |
| Qwen3.5-9B | 8.9 t/s | **28 t/s** |

## 大模型对比（vs vLLM）

vLLM 的支持不是非常稳定（新模型不太支持），不过速度会比 torch-npu 平均高一些。

| 模型 | Our framework | vLLM |
|------|---------------|------|
| Qwen3-32B | **10 t/s** | 显存不够 |
| GLM-4-32B | **10 t/s** | 显存不够 |
| Qwen3-14B | 21 t/s | 23 t/s |
| Ministral-3-14B | **21 t/s** | 4 t/s |

## ggml 自动优化加速（Qwen3-8B）

通过自动 compiler 优化和算子融合（完全自动化），加速超过 **50%**：

| 环境 | 精度/格式 | 框架/配置 | Generate 速度 |
|------|-----------|-----------|---------------|
| CANN 8.3 + torch_npu 2.8 | BF16 | 原生推理 | 11 t/s |
| CANN 8.3 | BF16 | vllm-ascend | 28 t/s |
| CANN 8.5 | Q8_0 | ggml Baseline | 27.15 t/s |
| CANN 8.5 | Q8_0 | ggml V cache 优化 | 37.70 t/s |
| CANN 8.5 | Q8_0 | ggml FA + Fusion（推荐） | **42.82 t/s** |

## Qwen Image 2512（大型 Diffusion 模型）

| 阶段 | Text encoder | Diffusion 10步 | VAE decoder | 端到端 |
|------|-------------|----------------|-------------|--------|
| Ours | 0.09s | 14.70s | 0.37s | **15.20s** |

## 结果对齐（Llama2-7B）

| 环境 | 框架/配置 | Generate 速度 |
|------|-----------|---------------|
| CANN 8.3 + torch_npu 2.8 | 原生推理 | 17 t/s |
| CANN 8.3 | vllm-ascend | 31 t/s |
| CANN 8.5 | ggml | **50 t/s** |

> 其他模型：Qwen-ASR 已经支持，Qwen-TTS 正在做整体测试。
