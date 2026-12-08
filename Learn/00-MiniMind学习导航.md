---
tags:
  - MOC
  - LLM
  - MiniMind
created: 2026-12-04
---

# MiniMind 手搓小模型学习导航

> [!tip] 使用说明
> - 平时随手记录的灵感与草稿放在 `learn_md_draft/`；
> - 经过概念校对与结构化整理后的正式卡片沉淀在本目录 `Learn/` 中，可在 Obsidian 右侧开启**关系图谱（Graph View）**查看知识点关联。

---

## 1. 宏观架构
- [[Learn/大模型架构|大模型架构：从标准 Transformer 到现代 LLM（Decoder-Only）]]

## 2. 深层稳定双基石：归一化（Normalization）与残差连接
- [[Learn/BatchNorm|BatchNorm（批归一化）]] —— 跨样本按列，CV 常用
- [[Learn/LayerNorm|LayerNorm（层归一化）]] —— 跨特征按行，标准 Transformer 标配
- [[Learn/RMSNorm|RMSNorm（均方根归一化）]] —— 去掉均值平移，现代 LLM / MiniMind 标配
- [[Learn/RMSNorm与Softmax双归一化辨析|RMSNorm 与 Softmax 辨析]] —— 特征稳压（保方向）vs 概率分蛋糕（加和为 1）
- [[Learn/残差连接与ResNet思想|残差连接（ResNet 思想）]] —— 前向原稿打补丁防退化，反向 `1 +` 梯度高速公路防消失

## 3. 词嵌入、位置编码与注意力机制（Attention）
- [[Learn/词嵌入与自注意力机制|词嵌入与自注意力机制：从静态词义到动态语境（3B1B 笔记）]]
- [[Learn/Self-Attention缩放点积注意力|Self-Attention：缩放点积公式、因果掩码与双 Softmax 防串台]]
- [[Learn/RoPE与YaRN|RoPE（旋转位置编码）与 YaRN 长度外推]]
- [[Learn/GQA与KVCache|GQA（分组查询注意力）、KV Cache 与 Attention 完整 6 步流]]
- [[Learn/线性层与大模型参数本质|线性层（nn.Linear）工作原理与大模型参数记忆库本质]]
- [[docs/rope-and-multi-head-attention|RoPE 与多头注意力学习笔记（详细公式推导）]]

## 4. 前馈网络、正则化与训练工程
- [[Learn/FFN前馈网络与SwiGLU|FFN 前馈网络与 SwiGLU]] —— 静态知识库、激活函数演进（Sigmoid/ReLU/SiLU）与 `8/3` 升维黄金比例
- [[Learn/Dropout与过拟合正则化|Dropout 随机失活与过拟合]] —— 训练绑沙袋防抱大腿 vs 推理全员满血上阵
- *待解锁*：`MoE 混合专家前馈网络与整网组装（Block & CausalLM）`
- *待解锁*：`Tokenizer（BPE）与自回归错位数据集（Shift-by-1）`
- *待解锁*：`交叉熵损失（MLE）、AdamW 与预训练循环`
