# DsaLightningIndexerScores 算子 API 描述

## 1. 算子简介

Mistral 5 Flash 稀疏注意力（DSA）前向 **Lightning Indexer** 因果打分融合核：
对 8 个 128 维索引头计算 `score[t, k] = sum_{h=0..7} (w[t, h] / 32) * ReLU(dot(q[t, h], keys[k]))`，并对未来位置 `k > p0 + t` 写入 `-inf` 掩码，直接输出 FP32 稀疏排序分数。
