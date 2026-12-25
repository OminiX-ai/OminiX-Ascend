# `glm53-ascend`

Pure-Rust + Ascend C (`dav-c220-vec`) native CANN 9.3 inference & serving engine for **GLM-5.3 (753B `GlmMoeDsaForCausalLM`)** on **single-node 8×** and **multi-node 2×8× (RoCE HCCL)** **Huawei Ascend 910B1** clusters — **zero Python runtime**, **zero PyTorch**, **zero `llama.cpp` / `ggml`**.

## Highlights

- **13 custom Ascend C `dav-c220-vec` AIV kernels** (`kernels/glm53_aiv_kernels.cpp`), compiled at build time via `ccec` + `ld.lld` and embedded directly into the binary.
- **Native FP16 Routed MoE (`aclnnGroupedMatmulV5` Group-128 W4A16) + FP16 `FRACTAL_NZ` Router** with `aux_stream` overlap for shared experts & KV/indexer scatter.
- **Absorbed MLA (`H=64, D_nope=512, D_rope=64`) + 21-Layer IndexShare DSA** (`aclnnSparseFlashAttention(attentionMode=2)` + `aclnnQuantLightningIndexerV3`).
- **Lossless Layer 78 Recursive MTP (`K=3`)** with post-norm hidden alignment & right-aligned fixed-pad `CapturedMtpGraph` (**`48.63 tok/s`** single-user `perf` / **`45.92 tok/s`** `2.59×` `throughput`, 128/128 byte-exact vs `K=0`).
- **Four Topologies (Single-Node HCCS + Cross-Node RoCE HCCL)**:
  - `perf` (8×910B1 `DP1/TP8/EP8`, up to **`623.2 tok/s`** HTTP `C=64`, `92.9K` KV tokens)
  - `throughput` (8×910B1 `DP2/TP4/EP8`, up to **`765.3 tok/s`** HTTP `C=128`, `111.1K` cluster KV tokens)
  - `cluster-perf` (2×8×910B1 RoCE `DP1/TP16/EP16`, ~27 GiB weights/card, `>350K` KV tokens)
  - `cluster-throughput` (2×8×910B1 RoCE `DP2/TP8/EP16`, intra-node HCCS TP8 per DP replica + cross-node RoCE EP16 MoE, `>700K` aggregate KV tokens)
- **OpenAI + Native OASP HTTP API**: `/v1/chat/completions` (SSE streaming, `<think>` `reasoning_content`, XML `tool_calls`), `/v1/completions`, `/v1/models`, `/health`, `/metrics`, and `/v1/oasp/{warm,pin,unpin,reprioritize,chat,kv/stats}` (**`10.97×`** TTFT speedup on ~5K-token agent contexts).

See **[`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md)** for full architecture, kernel tables, multi-node RoCE design, and live 8× Ascend 910B1 benchmark data.

## Quickstart

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common"
export HCCL_DETERMINISTIC=true

cargo test --lib
cargo build --release

# Single-node 8x910B1 (`perf` = DP1/TP8/EP8, `throughput` = DP2/TP4/EP8)
./target/release/glm53-ascend-serve --model /path/to/GLM-5.3-W4A8 --mode perf --port 8000 --spec-k 3

# Multi-node 2x8x910B1 RoCE HCCL (`cluster-perf` = DP1/TP16/EP16, `cluster-throughput` = DP2/TP8/EP16)
# Node 0:
./target/release/glm53-ascend-serve --model /path/to/GLM-5.3-W4A8 --mode cluster-perf --nnodes 2 --node-rank 0 --master-addr 10.0.0.1:29500 --port 8000 --spec-k 3
# Node 1:
./target/release/glm53-ascend-serve --model /path/to/GLM-5.3-W4A8 --mode cluster-perf --nnodes 2 --node-rank 1 --master-addr 10.0.0.1:29500 --spec-k 3
```
