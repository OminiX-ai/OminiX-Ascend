# ClampedRelu2 算子 API 描述

## 1. 算子简介

Mistral 5 Flash 全模型（4 层 Dense FFN + 37 层 Shared/Routed MoE）统一使用的有界平方 ReLU 激活函数：
$$y = \big(\max(s \cdot \tanh(x / s),\; 0)\big)^2, \quad s = 16.0$$
在 `dav-c220-vec` 上利用 $x \le 0$ 归零性质截断至 $[0, 20s]$ 后以纯 `Maxs/Mins/Exp/Div` 无溢出实现，`max_abs = 0.000000`。
