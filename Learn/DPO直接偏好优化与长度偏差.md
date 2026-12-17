---
tags:
  - LLM
  - 对齐
  - DPO
  - 损失函数
  - MiniMind
aliases:
  - DPO
  - 直接偏好优化
  - Direct Preference Optimization
  - DPO Loss
  - 长度偏差
created: 2026-12-17
---

# DPO 直接偏好优化、Loss 计算与长度偏差

> [!abstract] 一句话核心
> **逐个 Token 取对数概率，每条回答算一个分数，每对回答算一次偏好 Loss。** DPO（Direct Preference Optimization）让正在训练的模型相对冻结的参考模型，更偏向数据里标为 `chosen` 的回答。

> [!important] 读源码时先看这一行
> [原论文公式（7）](https://arxiv.org/pdf/2305.18290#page=4)把回答中各 Token 的对数概率**相加**。本仓库的 [`dpo_loss` 第 48～69 行](https://github.com/dHjeck/minimind-learn/blob/bbb16f2bd8bde3f0ebec1467ad2f052721aa407d/trainer/train_DPO.py#L48-L69) 在求和后又除以各自的有效 Token 数，取的是**平均值**。这个区别会影响长短回答的比较，甚至会改变两条回答的排序。

## 1. 谁来决定哪条回答更好？

假设用户问「中国的首都是哪里？」，数据集提前给出一对排好顺序的回答。

| 偏好标签 | 回答 |
| --- | --- |
| `chosen`，记为 $y_+$ | 中国的首都是北京。 |
| `rejected`，记为 $y_-$ | 中国的首都是上海。 |

[`DPODataset`](../dataset/lm_dataset.py) 读取的 `chosen` 和 `rejected` 各是一份包含 `user` 与 `assistant` 的消息列表。两边的问题应当相同。偏好标签也可以表达清晰度、语气等取舍，两条回答可能都符合事实。

| 角色 | 对这两条回答做什么 | 更新参数吗？ |
| --- | --- | --- |
| Policy / Actor（策略模型） | 计算当前模型给两条回答的概率 | 更新 |
| Reference（参考模型） | 用训练起点的模型计算同样的概率，提供比较基准 | 冻结 |

本仓库默认从 `full_sft` 初始化两者。Reference 用 `eval()` 切到评估模式，`requires_grad_(False)` 冻结参数，前向计算放在 `torch.no_grad()` 中。两边都直接读已有回答，不用当场生成，也不需要单独训练 Reward Model 或 Critic。

**会用正则表达式判断回答对错吗？** 不会。`generate_loss_mask` 逐段查找 `<|im_start|>assistant\n` 和 `<|im_end|>\n` 对应的 Token 序列，只划出计分范围。偏好来自 `chosen` 和 `rejected` 两个字段。把它们对调，训练目标就会变成更偏爱「上海」，损失函数无法自行查出首都在哪里。

## 2. 是给每个 Token 打分吗？

把上面的例子交给仓库 `model/` 下的 6400 词表和 `DPODataset`，只保留 `mask == 1` 的预测目标，实际得到下面两行。

```text
chosen    [中国][的][首][都是][北京][。][<|im_end|>][\n]    8 个
rejected  [中国][的][首][都是][上][海][。][<|im_end|>][\n]  9 个
```

**同样多的汉字，已经有了不同的 Token 数。** 「北京」是一个 Token（ID `6210`），「上海」拆成「上」（`568`）和「海」（`1781`）。本例连结束符和紧随的换行也计入长度。

看模型读完「中国的首都是」的那一刻。词表中有 6400 个候选，`chosen` 这一路取「北京」的概率，`rejected` 这一路先取「上」的概率，再根据多了「上」的前文取「海」的概率。每一步都沿着数据给出的真实前文计算，这就是 **Teacher Forcing**。

对照 [`train_DPO.py` 的 `logits_to_log_probs` 和 `train_epoch`](../trainer/train_DPO.py)，设一批有 $B$ 对回答，错位后的序列长度为 $S$，词表大小为 $V$。

| 操作 | 得到什么 |
| --- | --- |
| `x = ids[:-1]`，`y = ids[1:]`，`mask = mask[1:]` | 用当前位置预测下一个 Token，掩码随目标一起移动 |
| `torch.cat([chosen, rejected], dim=0)` | 前 $B$ 行是偏好回答，后 $B$ 行是对应的另一条回答 |
| `F.log_softmax(logits, dim=2)` | 每个位置对整个词表的对数概率，形状 `[2B, S, V]` |
| `torch.gather(..., index=y.unsqueeze(2)).squeeze(-1)` | 只取数据里实际出现的那个 Token，形状 `[2B, S]` |
| `(log_probs * mask).sum(dim=1)` | 汇总每条回答的有效位置，形状 `[2B]` |

这里有两套掩码。`attention_mask` 让模型读到问题、忽略补齐位置。`mask` 决定哪些预测计入偏好分数。本例中用户问题提供上下文，只有助手回答及其结尾参与汇总。

## 3. 两个模型、两条回答，四个数怎么算成一个 Loss？

### 第一步，先算一条回答的分数

给定问题 $x$，模型 $M$ 在位置 $t$ 取到的值是 $\ell_{M,t}=\ln P_M(y_t\mid x,y_{<t})$。把一条回答中参与计分的 Token 数记为 $T_y$。

$$
\begin{aligned}
s_M^{\mathrm{sum}}(y) &= \sum_{t=1}^{T_y}\ell_{M,t} = \ln P_M(y\mid x) \\
s_M^{\mathrm{mean}}(y) &= \frac{1}{T_y}\sum_{t=1}^{T_y}\ell_{M,t}
\end{aligned}
$$

原版用第一行，因为自回归生成整条回答的条件概率要连乘，取对数后连乘变成求和。仓库用第二行，分母来自 `mask.sum(dim=1)`。即使两条回答都补齐到同样的长度，上面例子的分母依然分别是 8 和 9。

### 第二步，做两次减法

下面的 $s$ 可以代入求和或均值，四个数要用同一套算法。先看每条回答相对 Reference 改变了多少，再比较两条回答的变化。

$$
\begin{aligned}
d(y) &= s_{\mathrm{Actor}}(y)-s_{\mathrm{Ref}}(y) \\
\Delta &= d(y_+)-d(y_-)
\end{aligned}
$$

在原版里，$d(y)=\ln\frac{P_{\mathrm{Actor}}(y\mid x)}{P_{\mathrm{Ref}}(y\mid x)}$。例如生成同一句话的概率变为原来的 2 倍，$d(y)$ 就是 $\ln 2$。原论文把 $\beta d(y)$ 作为**隐式奖励**，同一问题下的公共常数在两条回答相减时消掉了。

代码先在每个模型内部做 `chosen - rejected`，再做 `Policy - Reference`。把括号展开，就能看出两种减法顺序完全等价。

```python
# 按仓库 dpo_loss 的逻辑简写，输入均为 [2B, S]
import torch.nn.functional as F


def dpo_loss(ref_log_probs, policy_log_probs, mask, beta=0.1):
    lengths = mask.sum(dim=1).clamp_min(1e-8)
    policy = (policy_log_probs * mask).sum(dim=1) / lengths
    ref = (ref_log_probs * mask).sum(dim=1) / lengths
    chosen_p, rejected_p = policy.chunk(2)
    chosen_r, rejected_r = ref.chunk(2)
    delta = (chosen_p - rejected_p) - (chosen_r - rejected_r)
    return -F.logsigmoid(beta * delta).mean()  # 对 B 个偏好对取平均
```

### 第三步，把偏好差变成二分类损失

$$
p_{\mathrm{pref}}=\sigma(\beta\Delta)
=\frac{1}{1+e^{-\beta\Delta}},
\qquad
L_{\mathrm{pair}}=-\ln p_{\mathrm{pref}}
$$

$p_{\mathrm{pref}}$ 表示模型在这对回答上给「`chosen` 更受偏好」分配的概率。它和模型逐字生成整句的概率是两个量。$\beta$ 缩放送入 Sigmoid 的差值，本仓库默认取 `0.1`。固定 $\beta>0$ 时，$\Delta$ 越大，$p_{\mathrm{pref}}$ 越接近 1，Loss 就越小。

> [!question] 刚开始两个模型完全一样，为什么还能学？
> 如果两边输出完全相同，则每条回答的 $d=0$。无论两条回答长度差多少，$\Delta=0$，$p_{\mathrm{pref}}=0.5$，单对 Loss 都是 $\ln 2\approx 0.6931$。
>
> 这时斜率 $\frac{\partial L}{\partial\Delta}=-\beta\,\sigma(-\beta\Delta)=-\beta/2$，仍有梯度！Reference 固定，优化器沿着增大 $\Delta$ 的方向调整 Actor。即使两条回答的生成概率都下降，只要 `rejected` 相对降得更多，原版 Loss 也可以变小。

## 4. 手算一遍，长回答真的更吃亏吗？

概率不超过 1，所以每多累加一个 Token，对数概率和只会减小或保持不变。假设一段回答中每个目标 Token 的条件概率都等于 `0.8`，前 10 个的对数概率和是 $10\ln 0.8\approx-2.23$，累加到 100 个就变成 $100\ln 0.8\approx-22.31$。**这个直觉对原始对数概率和成立。** 接下来把 Reference 放回来。

下面换用一组方便手算的假设数据。Reference 和 Actor 两列都是整条回答的对数概率和。

| 回答 | 有效长度 | Reference | Actor | 总变化 | 平均每个 Token 的变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chosen` | 100 | −25 | −22 | +3 | +0.03 |
| `rejected` | 10 | −3 | −4 | −1 | −0.10 |

| 算法 | 偏好差 $\Delta$ | $\beta\Delta$ | $p_{\mathrm{pref}}$ | 单对 Loss |
| --- | ---: | ---: | ---: | ---: |
| 原版求和 | $3-(-1)=4$ | 0.4 | 0.59869 | **0.5130** |
| 仓库均值 | $0.03-(-0.10)=0.13$ | 0.013 | 0.50325 | **0.6867** |

长回答在 Actor 下的原始分数依然更低（$-22<-4$），但它比参考模型提高了 3，短回答反而降低了 1。两种算法算出的偏好差都为正。**同一批数据换了分数尺度，不能凭 0.5130 比 0.6867 小就判定哪种算法训得更好。**

### Reference 能消掉所有长度影响吗？

把上表两条回答的长度固定为 100 和 10，只改变每个 Token 的平均变化。

| `chosen` 平均变化 | `rejected` 平均变化 | 求和版 $\Delta$ | 均值版 $\Delta$ |
| ---: | ---: | ---: | ---: |
| +0.10 | +0.10 | $10-1=9$ | 0 |
| −0.10 | −0.10 | $-10-(-1)=-9$ | 0 |
| +0.03 | +0.10 | $3-1=2$ | $0.03-0.10=-0.07$ |

前两行说明，**长度会放大累计的变化，正负两个方向都可能放大。** 最后一行里，长回答累计提高得更多，短回答平均每步提高得更多。两种算法给出了相反的排序。把正的 $\beta$ 统一调大或调小也无法改变这个符号差异。

取均值去掉了直接乘以长度的因素。若标注者经常偏爱篇幅长的回答，模型仍可能学到「多写更容易被选中」。[Park 等人在摘要和对话任务中的研究](https://aclanthology.org/2024.findings-acl.297/)记录了 DPO 利用篇幅偏好、生成更长回答的现象。评估时可以按长短分组，同时看回答质量和生成长度。

## 5. 回到「北京」和「上海」，哪些 Token 会收到梯度？

数据只告诉模型整条回答的偏好，没逐字标出哪个词错了。反向传播会沿着参与计分的 Token 回到 Actor。看两个容易混淆的细节。

- **开头相同。** 假设同一模型在相同上下文下给出相同分布，前四个 Token `[中国][的][首][都是]` 的对数概率逐项一致。原版求和时，这几项在相减中精确抵消。仓库取均值时，两边权重是 $1/8$ 和 $1/9$。若共同前缀的对数概率相对 Reference 总共变化了 $c$，它对 $\Delta$ 的贡献就是 $c/8-c/9=c/72$，未必为零。
- **句尾相同。** 两条回答都有句号，但一个接在「北京」后面，一个接在「上海」后面。前文不同，预测句号的概率也可能不同。结束符同理。

即使共同前缀的直接计分项抵消了，模型仍要读懂前缀才能预测后文。后续位置的损失仍然可以通过注意力机制影响模型处理前缀的方式。

> [!tip] 读训练日志时的自查
> 先看 `mask.sum` 数了哪些 Token，再看 `dpo_loss` 用求和还是均值，最后看 `loss.mean()` 在哪个维度取平均。脚本还会把 `outputs.aux_loss` 加到偏好损失上，手算的 $\ln 2$ 只对应两个模型输出一致时的纯 DPO 项。

## 相关笔记

- [[Learn/交叉熵损失函数|交叉熵损失与错位预测]] 解释了为什么要取目标 Token 的负对数概率。
- [[Learn/SFT数据集与稀疏标签掩码|SFT 数据集与稀疏标签掩码]] 讲解如何定位助手回复和结束符。
- [[Learn/人类偏好对齐与PPO强化学习|人类偏好对齐与 PPO]] 可以对照现场采样、奖励模型和 Critic 的分工。
- [[Learn/00-MiniMind学习导航|返回 MiniMind 学习导航]]
