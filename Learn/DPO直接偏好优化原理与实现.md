---
tags:
  - LLM
  - 对齐
  - DPO
  - RLHF
  - MiniMind
aliases:
  - DPO
  - Direct Preference Optimization
  - 直接偏好优化
  - dpo_loss
created: 2026-12-17
---

# DPO（直接偏好优化）：绕开奖励模型的极简对齐实战

> [!abstract] 一句话核心
> **DPO（Direct Preference Optimization，Rafailov et al., 2023）** 通过一步精妙的数学变换，证明了“语言模型自身的对数概率比，天然就是隐式的奖励模型”。它直接砍掉了 [[Learn/人类偏好对齐与PPO强化学习|PPO 四大金刚]] 中最费显存、最难训的 **`Reward` 裁判**和 **`Critic` 评论家**，只留 **Policy（正在训练的模型 🔥）** 和 **Reference（冻结的原版 SFT 备份 ❄️）** 两个模型，在静态 `(好回答 Chosen, 差回答 Rejected)` 数据对上用类似二分类交叉熵的稳定方式直接完成人类偏好对齐。

---

## 1. 从 PPO 到 DPO：为什么中小模型对齐首选 DPO？

| 对比维度 | 经典 RLHF（Reward + PPO） | **DPO（直接偏好优化）** |
| :--- | :--- | :--- |
| **同时驻留显存的模型数** | **4 个**（Actor + Reference + Reward + Critic） | **仅 2 个**（Policy + Reference，显存直接省一半！） |
| **是否需要在线采样生成？** | 需要（Actor 现场慢速逐词生成，再交裁判打分） | **不需要！** 直接读取离线静态 JSONL 数据对前向计算，速度极快 |
| **训练稳定性与调参难度** | 极难（强化学习超参数极其敏感，容易奖励黑客训崩） | **极稳**（本质退化为有监督对比损失，像训 SFT 一样省心） |
| **适用场景** | 超大规模模型追求极致上限，或有客观验证器的推理任务（GRPO） | 对齐人类语气、风格、安全拒答（MiniMind 等中小型项目首选） |

---

## 2. DPO 损失函数深度拆解（对照 `trainer/train_DPO.py`）

给定同一个问题 $x$、人类偏好的**好回答 $y_w$（Win / Chosen）**与**差回答 $y_l$（Lose / Rejected）**，DPO 的损失公式为：

$$\mathcal{L}_{\text{DPO}} = -\ln \sigma \Bigg( \beta \bigg[ \underbrace{\big(\ln \pi_\theta(y_w \mid x) - \ln \pi_{\text{ref}}(y_w \mid x)\big)}_{\text{好回答相对原版的提升幅度}} - \underbrace{\big(\ln \pi_\theta(y_l \mid x) - \ln \pi_{\text{ref}}(y_l \mid x)\big)}_{\text{差回答相对原版的提升幅度}} \bigg] \Bigg)$$

（代码中利用代数恒等式等价写成了：`pi_logratios - ref_logratios`，即 $(\ln \pi_\theta(y_w) - \ln \pi_\theta(y_l)) - (\ln \pi_{\text{ref}}(y_w) - \ln \pi_{\text{ref}}(y_l))$，数学结果完全相等！）

### 顺着公式看清它的 3 层物理直觉
1. **拉大好坏差距**：想让损失 $\mathcal{L}_{\text{DPO}}$ 变小，括号里的值必须越大越好——梯度会自动**推高好回答 $y_w$ 的生成概率，同时压低差回答 $y_l$ 的生成概率**。
2. **自带 `Reference` 防忘本狗绳**：为什么要减去参考模型 $\ln \pi_{\text{ref}}$？
   - 它衡量的不是绝对概率，而是**“相比原版 SFT 模型，你对好回答偏爱了多少、对差回答厌恶了多少”**；
   - 超参数 **$\beta$（通常取 `0.1`）** 控制狗绳松紧：$\beta$ 越大，越不允许新模型偏离原版 SFT 分布太远，防止模型为了拉大分差把正常语法忘光。
3. **Sigmoid 动态权重调节（$-\ln \sigma(\dots)$）**：
   - 当模型还没分清好坏（甚至觉得差回答概率更高，括号内 $< 0$）时，$-\ln \sigma$ 斜率极大，**狠狠给大梯度纠偏**；
   - 当模型已经明显偏爱好回答（括号内 $\gg 0$，$\sigma \to 1$）时，损失趋近 `0`、梯度自动变缓，**防止过度打压导致模型复读崩溃**！

---

## 3. `train_DPO.py` 与 `DPODataset` 四大代码工程技巧

### ① `torch.gather` 精准抠出目标词对数概率（第 33~43 行）
模型前向输出的 `logits` 形状是 `[B, L, 6400]`（每个位置有 6400 个候选词打分）：
1. 先用 `F.log_softmax(logits, dim=2)` 转成数值稳定的对数概率（比先 `softmax` 再 `log` 更防下溢）；
2. 再用 **`torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)`**，按真实答案 `y` 的词表编号，把每个位置上“实际说出的那个词”的 $\ln P$ 精准抠出来，形状浓缩为 `[B, L]`。

### ② 只算 `assistant` 区间 + 序列长度平均（第 49~54 行，防“长度偏见”！）
```python
seq_lengths = mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
policy_log_probs = (policy_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()
```
- **乘 `mask`**：和 [[Learn/SFT数据集与稀疏标签掩码|SFT 稀疏标签]] 一样，`user` 提问与 `<pad>` 位置的 `mask = 0`，确保对比信号 100% 只来自模型的回答部分；
- **为什么要除以回答长度 `seq_lengths`？** 因为每个词的概率 $P \in (0, 1)$，取对数 $\ln P$ **全是负数**！如果不除以长度直接求和，越长的回答累加的负数越多、总分天然越低，模型就会学出“回答越短越占便宜”的坏毛病（Length Bias）。求平均后长短句才能公平PK（`.clamp_min(1e-8)` 则是防止空掩码除零变 `NaN`）。

### ③ 好坏样本拼 Batch 一次前向算完（第 90~95 行 & 第 58~61 行）
每条 DPO 样本都有 `chosen` 和 `rejected` 两句话。代码没有傻傻地调两次 `model(...)`，而是用 `torch.cat([x_chosen, x_rejected], dim=0)` 在 Batch 维度拼成 `[2B, L]` **一次矩阵乘法全算完**，进 `dpo_loss` 后再用 `[:batch_size // 2]` 和 `[batch_size // 2:]` 对半劈开算差值，GPU 并行效率直接翻倍！

### ④ 极小学习率铁律
DPO 是在已经很成熟的 SFT 模型上做微调对齐，学习率必须调得**极小**（例如 `1e-8 ~ 5e-6`，比预训练低 2~4 个数量级），步子稍大就会破坏语言流畅度。

---

## 相关笔记
- 三兄弟终极防串台（为什么规则引擎现场加扣分是 GRPO 而非 DPO）：[[Learn/GRPO与后训练三兄弟终极辨析|GRPO 组相对策略优化与后训练三兄弟终极辨析]]
- 对齐总谱系与 PPO 四大金刚对比：[[Learn/人类偏好对齐与PPO强化学习|人类偏好对齐（Alignment）：RLHF、PPO 四大金刚与功劳分配]]
- 回答区间掩码扫描算法：[[Learn/SFT数据集与稀疏标签掩码|SFT 数据集工程与稀疏标签掩码]]
- 四大训练阶段全局坐标：[[Learn/大语言模型训练阶段与微调全景|大语言模型训练全景：四大成长阶段与微调手法]]
