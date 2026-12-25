---
tags:
  - MOC
  - LLM
  - ML
  - NLP
  - MiniMind
created: 2026-12-04
---

# MiniMind 手搓大模型 × 机器学习 × NLP 学习总导航

> [!tip] 知识库使用说明
> - 平时看视频、读论文的随手灵感与口述草稿放在 `learn_md_draft/`；
> - 经过概念纠偏、公式推导与代码逐行对照后的正式原子卡片沉淀在本目录 `Learn/` 中，可在 Obsidian 右侧开启**关系图谱（Graph View）**查看完整知识网络。

---

## 1. 宏观架构与全生命周期全景
- [[Learn/大模型架构|大模型架构：从 2017 标准 Transformer 到现代 LLM（Decoder-Only）]]
- [[Learn/大语言模型训练阶段与微调全景|大语言模型训练全景：四大成长阶段（Pretrain / SFT / DPO / RL）与微调手法（Full vs LoRA）]]

## 2. NLP 文本数字化入口：分词器与词嵌入
- [[Learn/Tokenizer分词算法与BPE词表工程|Tokenizer 分词算法与 Byte-Level BPE]] —— 分词演进、`6400 vs 32768` 压缩率与参数权衡、流式 UTF-8 防乱码缓冲
- [[Learn/词嵌入与自注意力机制|词嵌入与自注意力机制：从静态词义到动态语境（3B1B 笔记）]] —— 分布假说、反向传播塑造词空间与上下文消歧

## 3. 深层网络稳定双基石：归一化与残差连接
- [[Learn/BatchNorm|BatchNorm（批归一化）]] —— 跨样本按列，CV 常用及为何不适用 LLM
- [[Learn/LayerNorm|LayerNorm（层归一化）]] —— 跨特征按行，标准 Transformer 标配
- [[Learn/RMSNorm|RMSNorm（均方根归一化）]] —— 去掉均值平移，现代 LLM / MiniMind 门口稳压器
- [[Learn/RMSNorm与Softmax双归一化辨析|RMSNorm 与 Softmax 双“归一化”辨析]] —— 特征等比稳压（保方向）vs 概率分蛋糕（加和为 1）
- [[Learn/残差连接与ResNet思想|残差连接（ResNet 思想）]] —— 前向原稿打补丁防退化，反向 `1 +` 梯度高速公路防消失

## 4. Transformer 核心组件与推理解码（`model/model.py` & `eval.py`）
- [[Learn/线性层与大模型参数本质|线性层（nn.Linear）与大模型参数本质]] —— $y = xW$ 空间投影，为什么 99.9% 的知识记忆存在权重表里
- [[Learn/Self-Attention缩放点积注意力|Self-Attention：缩放点积公式、因果掩码与双 Softmax 防串台]] —— $\sqrt{d_k}$ 防饱和与 $-\infty \to 0$ 防偷看答案
- [[Learn/RoPE与YaRN|RoPE（旋转位置编码）与 YaRN 长度外推]] —— 绝对旋转点积出相对距离、高低频分治外推（附详细推导：[[docs/rope-and-multi-head-attention|RoPE 与多头注意力学习笔记]]）
- [[Learn/GQA与KVCache|GQA（分组查询注意力）、KV Cache 与 Attention 完整 6 步流]] —— `8:2` 分组共享省 `3/4` 显存与 `repeat_kv` 对齐
- [[Learn/FFN前馈网络与SwiGLU|FFN 前馈网络与 SwiGLU 门控机制]] —— 静态百科知识库、激活函数演进（Sigmoid / ReLU / SiLU）与 `8/3` 升维黄金比例
- [[Learn/整网组装与推理采样解码策略|整网组装细节与推理采样解码策略]] —— Weight Tying、`register_buffer`、原生裸 `Logits` vs 外围三棒解码，以及 `Temperature / Top-P / Repetition Penalty` 治复读

## 5. 预训练工程与机器学习优化基石（`trainer/trainer_pertrain.py`）
- [[Learn/交叉熵损失函数|交叉熵损失函数（Cross-Entropy）]] —— $-\ln(p)$ 扣分尺、开局 $\ln(6400)\approx 8.76$ 验算、`-100` 掩码与 Shift-by-1 错位预测
- [[Learn/AdamW优化器与训练稳定三件套|AdamW 优化器与训练稳定三件套]] —— SGD $\to$ Momentum $\to$ Adam $\to$ AdamW 解耦权重衰减、梯度累积与梯度裁剪
- [[Learn/余弦退火学习率调度|余弦退火学习率调度（Cosine Annealing）]] —— 下山步长控制，利用 $\cos(\pi \cdot t/T)$ 从 `100%` 平滑退火至 `10%`
- [[Learn/混合精度训练与GradScaler|混合精度训练（AMP）与 GradScaler]] —— `16位` 算矩阵 + `32位` 存底稿，放大救微小梯度与缩小还原（`FP16` vs `BF16`）
- [[Learn/Dropout与过拟合正则化|Dropout 随机失活与过拟合正则化]] —— 训练绑沙袋防抱大腿 vs 推理全员满血上阵

## 6. 后训练实战：SFT 指令微调、LoRA 与人类偏好对齐
- [[Learn/SFT数据集与稀疏标签掩码|SFT 数据集工程与稀疏标签掩码（SFTDataset 逐行拆解）]] —— 模板拼串防接缝错位、滑框抠标签、PyArrow 工具调用反序列化与双掩码分工
- [[Learn/LoRA低秩自适应微调|LoRA（低秩自适应微调）]] —— `A` 随机 `B` 全零的串联归零与反向点火玄机、闭包挂载与零延迟合体
- [[Learn/PPO与DPO的Loss计算实例|PPO 与 DPO 的 Loss 逐步算例（无公式）]] —— 用「北京」和「上海」算出 DPO 的偏好损失，再看 PPO 如何从整句奖励得到每个 Token 的优势、裁剪后的损失与 Critic 误差
- [[Learn/人类偏好对齐与PPO强化学习|人类偏好对齐（Alignment）与 PPO 强化学习]] —— 3H 原则、Reward 换头裁判、PPO 四大金刚、策略梯度裁剪与 Critic 逐词分锅
- [[Learn/DPO直接偏好优化原理与实现|DPO 直接偏好优化原理与实现]] —— 公式图解、`DPODataset` 空 `<think>` 清洗、`0/1` 掩码、`torch.gather` 与有效长度归一化
- [[Learn/DPO直接偏好优化与长度偏差|DPO Loss 手算与长度偏差]] —— 用「北京」和「上海」看逐 Token 计分，手算原版求和与仓库取均值为何会给出相反排序
- [[Learn/GRPO与后训练三兄弟终极辨析|GRPO 规则强化学习与后训练三兄弟（PPO / GRPO / DPO）终极防串台]] —— 组内平均替代 Critic、规则引擎判卷与大数定律洗冤

## 7. 前沿架构与顶会/大厂论文精读拓展
- [[Learn/KVCache前沿优化与MFlashKV|KV Cache 四大优化流派与 MiniMax MFlashKV 论文精读]] —— 稀疏 Indexer 提前 2 层预取、`4 KiB` SSD 页对齐、延迟隐藏不等式与 KL 自蒸馏梯度隔离
- [[Learn/全双工交互与快慢双脑架构|全双工多模态交互与快慢双脑架构（Higgs Realtime Duplex × OpenAI Skydive）]] —— 数据处理不等式防坍缩、`160 ms` 单模型双轨并行、`DisplayFrameFence` 帧栅栏预瞄、`GRPO` 元认知委派与“自训快脑 + LoRA 慢脑”实战蓝图
- *进阶选修待解锁*：`MoE（混合专家前馈网络）路由门控与负载均衡辅助损失`

---

## 8. 代码手搓与训练实战进度看板
- [x] `MokioMindConfig` & `RMSNorm` & `RoPE / YaRN`（`model/model.py`）
- [x] `Attention`（GQA + KV Cache + FlashAttention / 手写因果掩码）（`model/model.py`）
- [x] `FeedForward`（`SwiGLU` 门控）与整网组装（`25.83M` 参数 + Weight Tying + 错位交叉熵）（`model/model.py`）
- [x] `PretrainDataset / SFTDataset / DPODataset` 数据流水线（`dataset/lm_dataset.py`）
- [x] `trainer/trainer_pertrain.py`（已在 AutoDL 4090 上完成 `25.83M` 全量预训练，Loss 收敛至 `2.20`！）
- [x] `trainer/train_tokenizer.py`（亲手训练 BPE 分词器，完成 `6400` vs `32768` 词表压缩率与流式解码实验）
- [x] `model/model_lora.py`（手搓 LoRA 低秩外挂模块、动态挂载与独立权重存取）
- [x] `trainer/train_full_sft.py` & `eval.py`（修复工具调用反序列化，完成 `25.83M` Full SFT 与 `1024` 长上下文精修，配置重复惩罚采样）
- [x] 偏好对齐原理笔记（[[Learn/PPO与DPO的Loss计算实例|PPO 与 DPO 的 Loss 算例]] · [[Learn/人类偏好对齐与PPO强化学习|RLHF 与 PPO]] · [[Learn/DPO直接偏好优化原理与实现|DPO 原理与实现]] · [[Learn/DPO直接偏好优化与长度偏差|DPO Loss 与长度偏差]] · [[Learn/GRPO与后训练三兄弟终极辨析|GRPO]]）
- [x] `trainer/train_DPO.py` & `trainer/train_PPO.py`（已加入 DPO 训练脚本与 PPO 草稿）
- [ ] `偏好对齐实战（DPO / RLHF）`（用 `trainer/train_DPO.py` 跑偏好对训练，观察 Loss 和回答长度）
- [ ] `MoE 进阶`（路由门控与负载均衡辅助损失）
