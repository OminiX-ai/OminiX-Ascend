# MxFp4DequantBf16 算子 API 描述

## 1. 算子简介

严格符合 **OCP Microscaling Formats (MX) v1.0** 规范的 **FP4 E2M1 + Block-32 E8M0** 权重高速反量化算子。
在 Ascend 910B (`dav-c220-vec`) 上完全无标量循环，采用 **1 KB 256-entry FP16-Pair LUT 硬件 `vgather`** + **1 KB E8M0 LUT `vgather`** + **4-call `vbrcb` 32× 广播** + **2 级 `TQue` 软流水双缓冲**，将 `[7168, 1536]` 单专家权重反量化耗时从 `2865.8 µs` 压降至 **`44.2 µs`（`64.8×` 加速，630 GB/s HBM 带宽利用率）**。

## 2. 编码定义
- **E2M1 4-bit nibble 查表**：`[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`；每字节低 4 位为偶数列 `2j`，高 4 位为奇数列 `2j+1`。
- **E8M0 8-bit 尺度**：每 32 列共享 1 个 `uint8 s`；`s == 0` 精确对应 `2^-127`（IEEE-754 subnormal `0x00400000`），`s > 0` 对应 `float32_from_bits(s << 23)`。
