---
tags:
  - ML
  - DeepLearning
  - LLM
  - 优化器与学习率
  - 预训练
  - MiniMind
aliases:
  - AdamW
  - Adam
  - 优化器
  - 梯度累积
  - 梯度裁剪
  - accumulation_steps
  - grad_clip
created: 2026-12-17
---

# AdamW 优化器与训练稳定工程（梯度累积 & 梯度裁剪）

> [!abstract] 一句话核心
> 在训练主循环（`trainer_pertrain.py` / `train_full_sft.py` / `train_DPO.py`）中，把反向传播算出的梯度真正落地为安全、高效的参数更新，靠的是三大工程支柱：
> 1. **`AdamW` 优化器**：结合一阶动量（惯性防震荡）、二阶自适应步长（因材施教）与**解耦权重衰减（防权重膨胀过拟合）**，是现代大模型的绝对标准优化器；
> 2. **梯度累积（`accumulation_steps`）**：用“分期付款”在小显存显卡上数学等价地模拟超大 Batch Size；
> 3. **梯度裁剪（`clip_grad_norm_`）**：给梯度总长度加装“限速保险丝”，防止单条脏数据引发梯度爆炸一脚踹毁整个模型。

---

## 1. 机器学习优化器四代演进：从 `SGD` 到 `AdamW`

回想梯度下降基本式 $W_{t+1} = W_t - \text{lr} \cdot g_t$（$g_t$ 为当前步梯度）：

| 优化器代际 | 核心改进思想 | 解决的痛点 / 遗留缺陷 |
| :--- | :--- | :--- |
| **① `SGD`（随机梯度下降）** | 只看脚下这一步的瞬时梯度直接迈步 | 遇到狭长山谷会在两侧陡壁剧烈来回撞墙震荡，且所有参数共用死板步长 |
| **② `SGD + Momentum`（动量）** | 引入**物理惯性 $m_t$**（历史梯度的指数移动平均，像铁球滚下山） | 左右来回震荡的分量正负抵消，一致向前的方向不断加速 |
| **③ `Adam`（自适应矩估计）** | 同时维护**一阶动量 $m_t$（方向）** + **二阶动量 $v_t = \mathbb{E}[g^2]$（历史梯度平方均值）**，步长除以 $\sqrt{v_t} + \epsilon$ | **因材施教**：常年梯度大的高频参数自动缩小步长防过冲，梯度小的生僻词参数自动放大步长；但传统 L2 正则与 $\sqrt{v_t}$ 耦合失真 |
| **④ `AdamW`（解耦权重衰减）** | 把**权重衰减（Weight Decay）**从梯度里剥离出来，在更新末尾直接让权重乘以 $(1 - \text{lr}\cdot\lambda)$ 轻微向 `0` 收缩 | 彻底修复了 Adam 中正则化被自适应分母扭曲的缺陷，泛化更强、参数数值不虚胖，成为 **Transformer / LLM 唯一霸主** |

> [!tip] 为什么断点续训必须同时保存 `optimizer.state_dict()`？
> 在 `lm_checkpoint` 中，保存恢复权重不仅要存 `model`，还要存 `optimizer`——因为 `AdamW` 为全模型 `25.83M` 个参数中的**每一个参数**都单独记着两本历史账（一阶动量 $m_t$ 和二阶方差 $v_t$，这也是为什么训练显存比推理显存大好几倍）！如果续训时丢了这两本账，`AdamW` 瞬间失忆，开局前几百步梯度方向会剧烈抖动。

---

## 2. 梯度累积（`accumulation_steps`）：小显存白嫖大 Batch

单卡显存有限（例如一次最多塞下 `batch_size = 32`），但大模型训练需要足够大的有效批大小（如 `256`）才能让梯度方向平稳、不被个别怪句子带偏。代码是怎么用 `accumulation_steps = 8` 实现 `32 × 8 = 256` 等效大 Batch 的？

对照 `trainer_pertrain.py` 第 63~80 行，必须严丝合缝走完 **三步闭环**：
```python
# 1. 先把当前小批次的 Loss 除以累积步数 8（否则 8 次梯度相加会比真实均值放大 8 倍！）
loss = loss / args.accumulation_steps

# 2. 反向传播：PyTorch 默认会把新算出的梯度【累加 +=】到参数的 .grad 上，先别清空！
scaler.scale(loss).backward()

# 3. 攒够 8 个小批次后，才真正迈出一步修改权重表，并彻底清空梯度账本！
if step % args.accumulation_steps == 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)  # set_to_none=True 直接释放梯度内存，比填 0 更快更省显存
```
> 注：打印日志时别忘了 `current_loss = loss.item() * args.accumulation_steps` 乘回 `8`，才能看到真实的单步平均 Loss！

---

## 3. 梯度裁剪（`clip_grad_norm_`）：防梯度爆炸的最后保险丝

哪怕有 [[Learn/RMSNorm|RMSNorm]] 和 [[Learn/残差连接与ResNet思想|残差连接]]，预训练海量网页语料中偶尔也会撞上极度异常的乱码或极端分布样本，导致某一步突然算出一个大得离谱的梯度（Loss Spike / **梯度爆炸**），如果照单全收迈出去，一脚就会把训了几个小时的权重表踹废成 `NaN`。

### `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` 怎么工作？
1. **必须先 `scaler.unscale_(optimizer)` 还原真实梯度**：如果在 [[Learn/混合精度训练与GradScaler|GradScaler]] 放大 65536 倍的状态下去量长度，那每一步都会被误判超标！
2. **只缩长短，绝不改方向**：
   把全模型所有参数的梯度拼成一个超高维大向量 $g$，计算它的总模长 $\|g\|_2$：
   - 若 $\|g\|_2 \le 1.0$（健康正常）：**原封不动放行**；
   - 若 $\|g\|_2 > 1.0$（比如突然飙到 `50.0`）：把所有梯度统一乘以缩放系数 $\frac{1.0}{50.0}$，**保持指向谷底的方向丝毫不变，只把总模长强制按回安全上限 `1.0`**！

---

## 相关笔记
- 步长随训练进度如何变化：[[Learn/余弦退火学习率调度|余弦退火学习率调度（Cosine Annealing）]]
- 配合 `unscale_` 的混合精度流水线：[[Learn/混合精度训练与GradScaler|混合精度训练（AMP）与 GradScaler 放大器]]
- 过拟合与权重正则的另一翼：[[Learn/Dropout与过拟合正则化|Dropout 随机失活与过拟合正则化]]
