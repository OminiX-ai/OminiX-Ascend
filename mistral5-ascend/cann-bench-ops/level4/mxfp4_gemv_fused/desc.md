# MxFp4GemvFused 算子 API 描述

## 1. 算子简介

面向小批量解码与 MTP 投机验证（`T <= 8`）的 **直读 HBM 流式 OCP MXFP4 融合 GEMV 算子**，避免物化 22 MB BF16 反量化权重，并支持 3 种融合尾处理（`mode=0` 纯输出、`mode=1` 融合 `clamped_relu2`、`mode=2` 融合 `out += alpha[t] * y` 路由专家加权累加）。
在实机 Ascend 910B2 上通过硬件 `vgather` + `vbrcb` + `TQue` 2 级流水优化后，`[7168×1536] T=1` 耗时 **`81.8 µs`（`35.9×` 加速）**，`T=4` 仅 **`146.5 µs`（`36.6 µs/tok`）**，`max_abs = 0.000000`。
