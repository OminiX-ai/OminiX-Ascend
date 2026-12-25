# WideResidualFused 算子 API 描述

## 1. 算子简介

Mistral 5 Flash 3-Stream Wide Residual 跨子层/跨块融合算子：在单个 AIV Kernel 中完成
1. 可选双更新项叠加（`u + extra`，适配 MoE 路由专家 + 共享专家）；
2. 带可学习折扣率 `r_i = 1 - max_forget * sigmoid(ret_logit_i)` 与写入权重 `w_i = softmax(write_logit)_i` 的 3 流状态更新；
3. 主分支 `read_logit1` 加权读出 + `RMSNorm(weight1)`；
4. 可选 Shortcut MoE 分支 `read_logit2` 并行双读出 + `RMSNorm(weight2)`。

全模型 52 块消除 100+ 次小算子 launch 与反复 3 流 HBM 读写。
