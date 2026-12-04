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

## 2. 归一化机制（Normalization）
- [[Learn/BatchNorm|BatchNorm（批归一化）]] —— 跨样本按列，CV 常用
- [[Learn/LayerNorm|LayerNorm（层归一化）]] —— 跨特征按行，标准 Transformer 标配
- [[Learn/RMSNorm|RMSNorm（均方根归一化）]] —— 去掉均值平移，现代 LLM / MiniMind 标配

## 3. 位置编码与注意力机制（Attention）
- [[Learn/RoPE与YaRN|RoPE（旋转位置编码）与 YaRN 长度外推]]
- [[docs/rope-and-multi-head-attention|RoPE 与多头注意力学习笔记（详细公式推导）]]
- *待解锁*：`GQA 分组查询注意力、Causal Mask 与 KV Cache`（对应 `Attention.forward`）

## 4. 前馈网络与训练工程（待解锁）
- *待解锁*：`激活函数演进与 SwiGLU / MoE 前馈网络`
- *待解锁*：`Tokenizer（BPE）与自回归错位数据集（Shift-by-1）`
- *待解锁*：`交叉熵损失（MLE）、AdamW 与预训练循环`
