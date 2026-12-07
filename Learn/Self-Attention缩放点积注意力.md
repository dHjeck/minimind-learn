---
tags:
  - LLM
  - NLP
  - ML
  - Transformer
  - Attention
  - MiniMind
aliases:
  - Self-Attention
  - 自注意力机制
  - 缩放点积注意力
  - Scaled Dot-Product Attention
  - Causal Mask
created: 2026-12-07
---

# Self-Attention（缩放点积注意力与因果掩码）

> [!abstract] 一句话核心口诀
> **`Q`、`K` 算权重比例，`V` 出实际干货；Attention 里的 `Softmax` 是按比例混合 `V`（升级词向量），整个模型跑完最末尾的 `Softmax` 才是词表挑词输出 token。**

---

## 1. 核心公式与四步拆解

单头自注意力机制的完整数学表达式（含防偷看答案的因果掩码 $M$）为：

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$

设当前序列长度为 $L$，单头维度为 $d_k$（MiniMind 中 `hidden_size = 512, num_attention_heads = 8`，故 $d_k = 64$），则单个头内 $Q, K, V \in \mathbb{R}^{L \times d_k}$。顺着括号从里往外共分 **4 步**：

### ① 相关性打分：$Q K^T$
- 每个 token 的查询向量 $q_i$ 与序列中所有 token 的键向量 $k_j$ 做点积，得到形状为 $[L, L]$ 的原始注意力分数矩阵。
- 点积越大，代表位置 $i$ 认为位置 $j$ 与自己当前查询的信息越相关。

### ② 缩放防梯度消失：除以 $\sqrt{d_k}$（机器学习高频考点）
- **为什么要除以 $\sqrt{d_k}$（MiniMind 中即除以 $\sqrt{64} = 8$）？**
  - **概率统计视角**：假设 $q, k$ 各维独立、均值为 $0$、方差为 $1$，那么 $d_k$ 个乘积相加后，点积 $q \cdot k = \sum_{m=1}^{d_k} q_m k_m$ 的均值为 $0$，但**方差会放大到 $d_k$**（标准差变为 $\sqrt{d_k}$）。
  - **梯度优化视角**：维度越高，点积数值越容易出现极端大数（如 $+40, -30$）。直接送入 $\text{Softmax}$ 会把概率推向极端的 `0.9999...` 和 `0.0000...`（落入 **Softmax 饱和区**），此时导数趋近于 $0$，反向传播发生**梯度消失**，模型无法继续学习。除以 $\sqrt{d_k}$ 能把点积方差重新拉回 $1$。

> [!tip] 顺带复习：`Softmax` 自身的数值稳定性（防 `exp` 溢出）
> 工程实现 $\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ 时，若 $z_i = 100$，$e^{100}$ 在 `float16/32` 下会直接上溢成 `Inf`（产生 `NaN`）。因此底层算子都会先减去当前行的最大值 $c = \max_j z_j$：
> $$\text{Softmax}(z_i) = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}}$$
> 分子分母同除以 $e^c$ 数学结果完全不变，但最大指数被限制在 $e^0 = 1$，彻底杜绝上溢。

### ③ 防超前看答案：加上因果掩码 $+ M$（Causal Mask）
为了防止模型在训练时“偷看未来位置的标准答案”，当第 $i$ 个位置的 $Q$ 试图与未来第 $j > i$ 个位置的 $K$ 计算关系时，掩码矩阵 $M$ 会将上三角位置加上 $-\infty$：

> [!example] 3 个词的因果掩码与 Softmax 数值算例
> 假设一句话有 3 个 token，缩放后的分数矩阵 $\frac{Q K^T}{\sqrt{d_k}}$ 加上上三角掩码 $M$：
>
> $$\underbrace{\begin{bmatrix} 2.0 & 1.5 & 3.0 \\ 1.0 & 2.0 & 0.5 \\ 0.5 & 1.5 & 2.5 \end{bmatrix}}_{\text{原始缩放分数}} + \underbrace{\begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix}}_{\text{因果掩码 } M} = \begin{bmatrix} 2.0 & -\infty & -\infty \\ 1.0 & 2.0 & -\infty \\ 0.5 & 1.5 & 2.5 \end{bmatrix}$$
>
> 接着**按行**做 `Softmax`（利用 $e^{-\infty} = 0$）：
>
> $$\text{Softmax}(\dots) \approx \begin{bmatrix} 1.00 & 0 & 0 \\ 0.27 & 0.73 & 0 \\ 0.09 & 0.24 & 0.67 \end{bmatrix}$$
> - **第 1 行（词 1）**：未来词 2、词 3 权重严格变为 `0`，`100%` 只看自己；
> - **第 2 行（词 2）**：`27%` 看词 1，`73%` 看自己，未来词 3 权重为 `0`；
> - **第 3 行（词 3）**：`9%` 看词 1，`24%` 看词 2，`67%` 看自己。

### ④ 搬运语义干货：右乘 $V$（加权求和）
- 前三步算出来的注意力权重矩阵形状是 $[L, L]$，里面装的**只是百分比系数**，还不是语义特征向量。
- 最后一步右乘 $V \in \mathbb{R}^{L \times d_k}$，本质是用每一行的百分比对允许访问的各个词的 **$V$ 向量做加权求和**（例如上面词 2 的输出 $= 0.27 v_1 + 0.73 v_2 + 0 \cdot v_3$），输出形状变回 $[L, d_k]$，完成上下文特征融合。

---

## 2. 核心防串台：Transformer 里的「两个完全不同的 Softmax」

初学复述时最容易把 **Self-Attention 内部的 Softmax** 和 **模型最末尾输出选词的 Softmax** 混为一谈：

```mermaid
flowchart LR
    subgraph Layer["每一层 Transformer Block（重复 N 层）"]
        direction LR
        A["Q·Kᵀ / √d_k + Mask"] --> B["第1种 Softmax<br/>(对句内 L 个词算权重)"]
        B --> C["按权重混合 V<br/>(不选最大值！不输出词！)"]
    end
    Layer -- "跑完所有层后" --> D["Final RMSNorm + LM Head<br/>(映射到词表大小 6400)"]
    D --> E["第2种 Softmax<br/>(对词表 6400 个词算概率)"]
    E --> F["采样 / 选最高概率<br/>输出下一个 Token"]
```

| 对比维度 | 第 1 种：Attention 内部的 `Softmax` | 第 2 种：模型最末尾 `LM Head` 后的 `Softmax` |
| :--- | :--- | :--- |
| **所在位置与次数** | **每一层 Attention 内部都有**（MiniMind 共 8 层算 8 次） | **整个模型最末尾出口只有 1 次** |
| **归一化的对象** | **当前句子内部的 $L$ 个 token**（决定前面每个词占多少注意力比例） | **整个词表里的 `vocab_size`（6400）个候选词**（决定下一个词是谁的概率） |
| **算完之后的操作** | **加权求和混合 $V$ 向量**，继续往下一层传隐藏向量 | **解码选词（输出 token ID）**：贪心选最大概率，或按 Temperature / Top-P 采样 |
| **常见误区纠正** | ❌ 绝不是在这里“挑概率最高的 Key 输出 token”！ | ❌ 这里已经没有 `K` 和 `V` 了，输入是最终隐藏状态映射出的 `Logits` |

---

## 3. 费曼复述自查清单

> [!warning] 复习脱稿自测：4 个必问问题
> 1. **在 `Self-Attention` 里，`Q` 和 `K` 更重要，还是 `V` 也一样重要？**
>    - ✅ 缺一不可：`Q`、`K` 只算出“听谁的、听几成”（空头百分比），真正装语义干货、被搬运求和来更新词向量的是 **`V`**。
> 2. **`Self-Attention` 过完 `Softmax` 后，是挑概率最高的那一个 `Key` 输出吗？**
>    - ✅ **不是！** Attention 里的 `Softmax` 不挑最大值也不输出词，而是拿整组概率分布对所有历史词的 **`V` 做加权平均**；挑词输出是整个模型最后一层 `LM Head` 之后的事。
> 3. **为什么因果掩码要把未来位置设为 `-∞` 而不是直接设为 `0`？**
>    - ✅ 因为掩码是在 **`Softmax` 之前**加到分数上的！如果在 `Softmax` 前把分数设为 `0`，因为 $e^0 = 1 > 0$，过完 `Softmax` 依然会分到非零概率（偷看到答案）；只有设为 $-\infty$，才有 $e^{-\infty} = 0$，保证未来词权重彻底归零。
> 4. **公式里为什么要除以 $\sqrt{d_k}$？**
>    - ✅ 防止高维点积方差过大导致数值极端化，避免落入 `Softmax` 平坦饱和区引发**梯度消失**。

---

## 相关笔记
- 前置语义直觉：[[Learn/词嵌入与自注意力机制|词嵌入与自注意力机制：从静态词义到动态语境]]
- 现代省显存升级实现：[[Learn/GQA与KVCache|GQA（分组查询注意力）与 KV Cache]]
- 投影矩阵与参数本质：[[Learn/线性层与大模型参数本质|线性层（nn.Linear）与大模型参数本质]]
- 位置信息如何注入 $Q, K$：[[Learn/RoPE与YaRN|RoPE（旋转位置编码）与 YaRN 长度外推]]
- 多头子空间投影细节：[[docs/rope-and-multi-head-attention|RoPE 与多头注意力学习笔记]]
- 宏观架构全景：[[Learn/大模型架构|大模型架构：从标准 Transformer 到现代 LLM]]
