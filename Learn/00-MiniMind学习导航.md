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

## 1. 宏观架构与训练全景
- [[Learn/大模型架构|大模型架构：从标准 Transformer 到现代 LLM（Decoder-Only）]]
- [[Learn/大语言模型训练阶段与微调全景|大语言模型训练全景：四大成长阶段（Pretrain/SFT/DPO/RL）与微调手法（Full vs LoRA）]]
- [[Learn/SFT数据集与稀疏标签掩码|SFT 数据集与稀疏标签掩码（SFTDataset 逐行拆解）]] —— 模板拼串防接缝错位、滑框抠标签、Function Calling 注入与双掩码分工
- [[Learn/LoRA低秩自适应微调|LoRA（低秩自适应微调）：串联相乘归零与反向点火玄机、闭包挂载实现]]
- [[Learn/人类偏好对齐与PPO强化学习|人类偏好对齐（Alignment）：RLHF、PPO 四大金刚、策略梯度裁剪与逐词功劳分配]]
- [[Learn/DPO直接偏好优化与长度偏差|DPO 直接偏好优化、Loss 计算与长度偏差]] —— 用「北京」和「上海」看逐 Token 计分，手算原版求和与仓库取均值为何会给出相反排序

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

## 4. 前馈网络、正则化与预训练工程
- [[Learn/FFN前馈网络与SwiGLU|FFN 前馈网络与 SwiGLU]] —— 静态知识库、激活函数演进（Sigmoid/ReLU/SiLU）与 `8/3` 升维黄金比例
- [[Learn/Dropout与过拟合正则化|Dropout 随机失活与过拟合]] —— 训练绑沙袋防抱大腿 vs 推理全员满血上阵
- [[Learn/交叉熵损失函数|交叉熵损失函数（Cross-Entropy）]] —— $-\ln(p)$ 扣分尺、开局 $\ln(6400)\approx 8.76$ 验算、`-100` 掩码与错位预测
- [[Learn/余弦退火学习率调度|余弦退火学习率调度（Cosine Annealing）]] —— 梯度下降步长控制，利用 $\cos(\pi \cdot t/T)$ 从 `100%` 平滑退火至 `10%`
- [[Learn/混合精度训练与GradScaler|混合精度训练（AMP）与 GradScaler]] —— `16位` 算矩阵 + `32位` 存底稿，先放大救微小梯度再缩小改表（`FP16` vs `BF16`）
- *代码已完成，理论待复盘*：`整网组装细节（register_buffer 与 Weight Tying 首尾权重共享）`
- *待解锁*：`AdamW 优化器、梯度裁剪/累积与预训练主循环（trainer_pertrain.py）`
- *进阶选修*：`MoE 混合专家前馈网络`

---

## 5. 前沿架构与论文精读拓展
- [[Learn/KVCache前沿优化与MFlashKV|KV Cache 四大优化流派与 MiniMax MFlashKV 论文精读]] —— 稀疏 Indexer 提前 2 层预取、`4 KiB` SSD 页对齐与延迟隐藏不等式

---

## 6. 代码手搓进度看板
- [x] `MokioMindConfig` & `RMSNorm`（`model/model.py`）
- [x] `RoPE` & `YaRN` 旋转频率预计算与旋转注入（`model/model.py`）
- [x] `Attention`（GQA + KV Cache + FlashAttention / 手写因果掩码）（`model/model.py`）
- [x] `FeedForward`（`SwiGLU` 门控前馈网络）（`model/model.py`）
- [x] `MokioMindBlock` / `MokioMindModel` / `MokioMindForCausalLM`（`25.83M` 参数 + 自回归错位交叉熵损失）
- [x] `PretrainDataset` 预训练数据集与 Tokenizer 对接（`dataset/lm_dataset.py`）
- [x] `trainer/trainer_utils.py` & `trainer/trainer_pertrain.py`（已在 AutoDL 4090 上完成 `25.83M` 预训练，Loss 收敛至 `2.20`！）
- [x] `trainer/train_tokenizer.py`（亲手训练 BPE 分词器，完成 `6400` vs `32768` 词表压缩率实验）
- [x] `model/model_lora.py`（手搓 LoRA 低秩外挂模块、动态挂载与独立权重存取）
- [x] `trainer/train_full_sft.py`（修复 `SFTDataset` 工具调用反序列化，完成 `25.83M` Full SFT 训练与 `1024` 长上下文精修）
- [x] 偏好对齐原理笔记（[[Learn/人类偏好对齐与PPO强化学习|RLHF 与 PPO]] · [[Learn/DPO直接偏好优化与长度偏差|DPO Loss 与长度偏差]]）
- [ ] `偏好对齐实战（DPO / RLHF）`（下一步用 `trainer/train_DPO.py` 跑偏好对训练，观察 Loss 和回答长度）
