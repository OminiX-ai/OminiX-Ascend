# MoeRouterNormalizedSigmoidTopK512 算子 API 描述

## 1. 算子简介

Mistral 5 Flash 512 专家 LatentMoE 专用融合路由算子：`sigmoid(logits)` 得到路由分数，支持 `logit` / `prob` 空间负载均衡偏置选出 Top-10 专家，并按 `NORMALIZED_SIGMOID` 归一化后乘以 `routed_scale = 3.16`。
