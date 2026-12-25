# GatedDeltaProductStep 算子 API 描述

## 1. 算子简介

Mistral 5 Flash（`NemoChonk-Flash-422B-A24B-Preview`）核心状态空间混合器 **Gated Delta Product (GDP)** 的单核融合前向算子。
与传统 Rank-1 Delta Attention（如 KDA / GDN）不同，GDP 在每个 token 步内执行 **Rank-3 Householder 状态更新（`num_householder = 3`）**，并在 Ascend 910B `dav-c220-vec` 上将每头状态 `S[V=64, K=128]`（FP32，仅 32 KB）全程驻留在 Unified Buffer（UB）中，支持多 token 预填充与 **Depth-3 MTP 无损投机验证快照回滚**（`save_snaps = true`）。

## 2. 数学定义

对每个头 $h \in [0, H)$ 与每个时间步 $t \in [0, T)$：
1. 标量衰减（带下界截断 `lower_bound = -20.0`）：
   $$g_t = \max\Big(-\exp(A_{\log, h}) \cdot \text{softplus}(d_t + \text{dt\_bias}_h),\; \text{lower\_bound}\Big),\quad S \leftarrow \exp(g_t) \cdot S$$
2. 连续 3 步 Householder Rank-1 更新（$j \in \{0,1,2\}$）：
   - $\hat{k}_{t,j} = k_{t,j} / \sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}$（L2 归一化）
   - $\beta_{t,j} = 2 \cdot \sigma(b_{t,j}) \in (0, 2)$（Householder 反射因子）
   - $\delta = v_{t,j} - S \hat{k}_{t,j}$
   - $S \leftarrow S + \beta_{t,j} \cdot (\delta \otimes \hat{k}_{t,j})$
3. 查询读取：
   - $\hat{q}_t = q_t / \sqrt{\|q_t\|_2^2 + 10^{-6}}$
   - $y_t = \text{q\_scale} \cdot (S \hat{q}_t)$，其中 $\text{q\_scale} = K^{-1/2} = 128^{-1/2}$
4. 若 `save_snaps = 1`，记录每步末态 $S_t$ 至 `out_state[t, h, 64, 128]` 供 MTP 回滚；否则仅写出最终状态 `out_state[h, 64, 128]`。

## 3. 实机 910B 基准性能
- **Ascend 910B2 (`H=5, T=1`, 40 AIV cores, `dav-c220-vec`)**：**`12.8 µs / 层`**（完整 40 层 GDP 仅 **`0.51 ms`**），对比 FP64 参考 `max_abs = 0.000000`。
