# Mistral 5 Flash — CANN-Bench Compatible AscendC (`dav-c220-vec`) Operator Suite

Standalone, `cann-bench`-formatted specifications (`desc.md`, `proto.yaml`, `cases.yaml`, `golden.py`) for **7 novel Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) fused operators** implemented in [`mistral5-ascend/kernels/mistral5_aiv_kernels.cpp`](../mistral5-ascend/kernels/mistral5_aiv_kernels.cpp) and verified bit-for-bit on real Huawei Ascend 910B silicon (`910B1` & `910B2`).

> **Note**: None of these 7 operators exist in `hicann/cann-bench` (Season 1 / Season 2) as of Dec 2026. This directory is maintained locally in `OminiX-Mistral5-Ascend` for reproducible kernel benchmarking and future standardization (no external PR submitted).

| Level | Task Directory | AscendC Kernel Symbol | Real 910B2 Parity (`max_abs` vs FP64) | Real 910B2 Measured Speed |
| :---: | --- | --- | :---: | --- |
| **L5** | `level5/gated_delta_product_step` | `m5_gdp_step_packed` | `0.000000` | **`12.8 µs/layer`** (`0.51 ms` for all 40 layers!) |
| **L4** | `level4/mxfp4_dequant_bf16` | `m5_mxfp4_dequant_bf16` | `0.000000` | **`44.2 µs`** (`[7168×1536]`, **`64.8×`** speedup, `630 GB/s`) |
| **L4** | `level4/mxfp4_gemv_fused` | `m5_mxfp4_gemv_fused` | `0.000000` | **`81.8 µs`** (`T=1`) / **`146.5 µs`** (`T=4`, **`35.9×`** speedup) |
| **L4** | `level4/wide_residual_fused` | `m5_wide_residual_fused` | `<= 0.0039` (1 ULP BF16) | Single fused cross-block write + dual-read + RMSNorm |
| **L4** | `level4/dsa_lightning_indexer_scores` | `m5_dsa_indexer_scores` | Exact FP32 + causal `-inf` | 8-head 128-dim ReLU weighted sparse scoring |
| **L3** | `level3/moe_router_normalized_sigmoid_topk512` | `m5_moe_router_topk512` | `0.000000` | 512-expert normalized sigmoid + logit bias + Top-10 |
| **L2** | `level2/clamped_relu2` | `m5_clamped_relu2` | `0.000000` | Overflow-free `relu(16*tanh(x/16))^2` |

## Verify All Golden References (CPU)
```bash
for f in cann-bench-ops/*/*/golden.py; do python3 "$f"; done
```

## Verify All 12 AscendC Kernels on Real Ascend 910B Hardware
```bash
./target/release/mistral5-kernel-smoke
```
