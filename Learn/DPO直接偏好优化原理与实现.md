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
  - DPODataset
created: 2026-12-17
---

# DPO（直接偏好优化）：公式剥洋葱与代码逐行拆解

> [!abstract] 一句话核心
> **DPO（Direct Preference Optimization，Rafailov et al., 2023）** 通过一步精妙的数学变换，证明了“语言模型自身的对数概率比，天然就是隐式的奖励模型”。它直接砍掉了 [[Learn/人类偏好对齐与PPO强化学习|PPO 四大金刚]] 中最费显存、最难训的 **`Reward` 裁判**和 **`Critic` 评论家**，只留 **Policy（正在训练的新模型 🔥）** 和 **Reference（冻结的原版 SFT 照妖镜 ❄️）** 两个模型，在静态 `(好回答 Chosen, 差回答 Rejected)` 数据对上直接拉大好坏概率差。

---

## 1. 从 PPO 到 DPO：为什么中小模型对齐首选 DPO？

| 对比维度 | 经典 RLHF（Reward + PPO） | **DPO（直接偏好优化）** |
| :--- | :--- | :--- |
| **同时驻留显存的模型数** | **4 个**（Actor + Reference + Reward + Critic） | **仅 2 个**（Policy + Reference，显存直接省一半！） |
| **是否需要在线采样生成？** | 需要（Actor 现场慢速逐词生成，再交裁判打分） | **不需要！** 直接读取离线静态 JSONL 数据对前向计算，速度极快 |
| **训练稳定性与调参难度** | 极难（强化学习超参数极其敏感，容易奖励黑客训崩） | **极稳**（本质退化为有监督对比损失，像训 SFT 一样省心） |
| **适用场景** | 超大规模模型追求极致上限，或有客观验证器的推理任务（[[Learn/GRPO与后训练三兄弟终极辨析\|GRPO]]） | 对齐人类语气（如蒸馏 GPT-4 排版风格）、安全拒答（MiniMind 首选） |

---

## 2. DPO 损失公式“从里往外剥洋葱”三步详解

![[image/dpo_loss_formula.png|520]]

$$L_{\text{DPO}} = -\log \sigma \left( \beta \left[ \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right] \right)$$

### 第一步：10 秒认全括号里的 4 个角色
面对用户提的同一个问题 $x$：
- **$y_w$（`w` = Win 赢家）**：人类挑出的**好回答**（`chosen`）；
- **$y_l$（`l` = Lose 输家）**：人类挑出的**差回答**（`rejected`）；
- **$\pi_\theta$（分子）**：**正在训练的新模型**说出该回答的概率；
- **$\pi_{\text{ref}}$（分母）**：**冻结的原版老模型（照妖镜）**说出该回答的概率。

### 第二步：看中括号 `[ ... ]` ——「相比老自己，你把好坏差距拉开了多少？」
代入两个直观数字秒懂：
1. **左项 $\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}$（对好回答偏爱了多少）**：假如老模型说好回答的概率是 `10%`，新模型涨到 `40%`（翻 4 倍，比值 $> 1$），取对数得**正分**（如 **`+1.4`**）；
2. **右项 $\log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$（对差回答偏爱了多少）**：假如老模型说差回答的概率是 `20%`，新模型压到 `5%`（缩为 1/4，比值 $< 1$），取对数得**负分**（如 **`-1.4`**）；
3. **两项相减**：`(+1.4) - (-1.4)` = **`+2.8`**！（再乘外侧狗绳系数 $\beta \approx 0.1$，防止为拉分差改得太猛忘掉基础语法）。
   - **目标**：中括号算出来的相对分差**越正、越大越好**！（若为负数，说明新模型学反了，反而更偏爱差回答）。

### 第三步：看蓝圈里的 `-log σ(...)` —— 两个老熟人套娃！
1. **`σ(...)` 就是 [[Learn/FFN前馈网络与SwiGLU|Sigmoid 函数]]（转成 `0 ~ 1` 的“站队正确率”）**：
   - 中括号为大正数（好回答远压差回答）$\rightarrow \sigma \approx \mathbf{0.99}$（99% 站对队！）；
   - 中括号为负数（反而偏爱差回答）$\rightarrow \sigma \approx \mathbf{0.01}$（站反队了！）。
2. **`-log(...)` 就是 [[Learn/交叉熵损失函数|交叉熵扣分尺]]**：
   - 站对队了：$- \log(0.99) \approx \mathbf{0}$（几乎不扣分，且差距够大后梯度自动变缓停手，不把模型逼成复读机）；
   - 站错队了：$- \log(0.01) \approx \mathbf{4.6}$（**Loss 暴涨重罚！** 反向传播立刻推高 $\pi_\theta(y_w)$、压低 $\pi_\theta(y_l)$）。

### 为什么图里是分数除法，`train_DPO.py` 里却全是减法？
利用高中对数恒等式 **$\log(A / B) = \log A - \log B$**，中括号直接化简为代码第 63~68 行的两行纯减法与现成算子：
```python
pi_logratios  = chosen_policy_log_probs - reject_policy_log_probs  # 新模型好坏对数差
ref_logratios = chosen_ref_log_probs    - reject_ref_log_probs     # 老模型好坏对数差
logits = pi_logratios - ref_logratios                              # 等价于图中的中括号 [...]
loss = -F.logsigmoid(beta * logits)                                # 等价于蓝圈的 -log σ(β * [...])
```

---

## 3. `DPODataset` 数据处理三大细节（对照 `dataset/lm_dataset.py`）

### ① 第 300 行 vs 第 311 行：`tokenize=False` 两步走
- **第 300 行 `apply_chat_template(chosen, tokenize=False)`**：**还没有转成数字 Token！** 故意设 `tokenize=False` 先把字典列表拼成**纯文本字符串**，为的是让第 303 行能在字符串上做 `.replace()` 清洗；
- **第 311 行 `self.tokenizer(chosen_prompt, truncation=True, padding="max_length")`**：这步才真正把字符串转成数字 Token，并一键包办了 `SFTDataset` 里手搓的“超长截断 + 不足补 `<pad>`”。

### ② `post_processing_chat`：为什么删掉 `95%` 的空 `<think></think>`，却故意留 `5%`？
- 新版 `chat_template` 渲染普通无推理对话时常自动套上空壳 `<think>\n\n</think>\n\n`；**删掉 `95%`** 是防止模型养成每次说话前先吐一对无意义空标签的怪癖；
- **故意保留 `5%` 当“疫苗”**：因为聊天前端的**「关闭深度思考」开关**（见 `tokenizer_config.json` 末尾 `enable_thinking=False`）正是靠预先往末尾塞入 `<think>\n\n</think>\n\n` 暗示模型跳过思考直接作答——留 `5%` 能让模型认识这个开关暗号而不懵圈！

### ③ `generate_loss_mask`：与 SFT `generate_labels` 的双胞胎对比
滑动窗口搜 `bos_id` 和 `eos_id` 的代码一字不差，唯独填的数字从 `-100 / 词ID` 换成了 **`0 / 1`**：

```text
对应的词:        [<|im_start|>, user, \n, 1+1=, <|im_end|>,\n, <|im_start|>, assistant, \n,  2,  <|im_end|>,\n, <pad>]
SFT 的 labels:   [-100,        -100,-100,-100, -100,     -100,-100,        -100,     -100, 17,  2,        12, -100 ] (喂交叉熵 ignore_index=-100)
DPO 的 loss_mask:[  0,           0,   0,   0,    0,        0,   0,           0,        0,   1,  1,         1,   0  ] (直接做乘法过滤 + 求和算字数!)
```

---

## 4. `train_DPO.py` 四大代码工程技巧

1. **`torch.gather` 抠目标词对数概率（第 33~43 行）**：对模型原生吐出的 `[B, L, 6400]` 打分矩阵做 `F.log_softmax`，再用 `torch.gather` 按真实词编号 `y` 抠出每个位置实际词的 $\ln P$（浓缩为 `[B, L]`）。
2. **乘 `mask` 过滤 + 除以回答长度防“长度偏见”（第 49~54 行）**：`(log_probs * mask).sum(dim=1) / mask.sum(dim=1)`——既把 `user` 提问乘 `0` 剔除，又通过除以回答词数求平均，防止长句子因为累加更多负数 $\ln P$ 而天然吃亏（Length Bias）。
3. **好坏样本拼 `[2B, L]` 一次前向算完（第 90~95 行）**：`torch.cat([x_chosen, x_rejected], dim=0)` 合并送入显卡算一次，进 `dpo_loss` 再按 `[:B]` 与 `[B:]` 对半劈开，GPU 吞吐翻倍。
4. **极小学习率铁律**：DPO 微调学习率极小（如 `1e-8 ~ 5e-6`），步子稍大就会破坏 SFT 练好的语言流畅度。

---

## 相关笔记
- 三兄弟终极防串台（为什么规则引擎现场加扣分是 GRPO 而非 DPO）：[[Learn/GRPO与后训练三兄弟终极辨析|GRPO 组相对策略优化与后训练三兄弟终极辨析]]
- 对齐总谱系与 PPO 四大金刚对比：[[Learn/人类偏好对齐与PPO强化学习|人类偏好对齐（Alignment）：RLHF、PPO 四大金刚与功劳分配]]
- 回答区间掩码扫描算法：[[Learn/SFT数据集与稀疏标签掩码|SFT 数据集工程与稀疏标签掩码]]
- 模型原生 `Logits` 输出与外围解码对比：[[Learn/整网组装与推理采样解码策略|整网组装细节与推理采样解码策略]]
