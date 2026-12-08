---
tags:
  - ML/归一化
  - LLM
  - MiniMind
aliases:
  - RMS Norm
  - 均方根归一化
created: 2026-12-04
---

# RMSNorm（均方根归一化）

> [!abstract] 一句话核心
> **RMSNorm（Root Mean Square Layer Normalization）** 是 [[Learn/LayerNorm|LayerNorm]] 的轻量化变体。它**去掉了“计算均值 $\mu$”和“减去均值（平移中心化）”以及偏置项 $\beta$**，只通过均方根（RMS）对向量做**纯缩放**，在几乎不损失模型效果的前提下显著降低了计算与访存开销，是 LLaMA、Qwen、DeepSeek 与 MiniMind 的标配。

---

## 1. 从 LayerNorm 到 RMSNorm 的公式演进

对比单个 token 向量 $x \in \mathbb{R}^D$ 的计算过程：

- **[[Learn/LayerNorm|LayerNorm]]（平移 + 缩放）**：
  $$y = \frac{x - \mu}{\sqrt{\frac{1}{D}\sum_{i=1}^{D}(x_i - \mu)^2 + \epsilon}} \odot \gamma + \beta$$

- **RMSNorm（仅缩放）**：
  $$\text{RMS}(x) = \sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon}$$
  $$y = \frac{x}{\text{RMS}(x)} \odot \gamma$$

### 为什么去掉均值依然有效？
研究者（Zhang & Sennrich, 2019）发现：LayerNorm 让训练稳定的核心功臣是**缩放不变性（Re-scaling Invariance）**——即把向量模长约束在稳定尺度（均方根为 $1$），而不是平移不变性（把均值拉回 $0$）。少算一次均值遍历，在 GPU 上可以减少约 $10\% \sim 40\%$ 的归一化耗时（省去一次读写显存的归约操作）。

---

## 2. 直观数值例子

> [!example] 对 `[10, 20, 30]` 做 RMSNorm（设 $\gamma = [1, 1, 1]$）
> 1. **求平方均值**：$\frac{10^2 + 20^2 + 30^2}{3} = \frac{100 + 400 + 900}{3} = 466.67$
> 2. **求均方根 $\text{RMS}(x)$**：$\sqrt{466.67} \approx 21.60$
> 3. **缩放原向量**：$\frac{[10, 20, 30]}{21.60} \approx [0.463, 0.926, 1.389]$
>
> 可以验证输出向量的平方均值：$\frac{0.463^2 + 0.926^2 + 1.389^2}{3} \approx 1.0$。

---

## 3. 常见认知误区纠正

> [!warning] 三个最容易混淆的细节
> 1. **均值不再是 $0$，标准差也不再严格是 $1$**：因为去掉了减均值操作，正数输入缩放后依然是正数（如上面的 `[0.463, 0.926, 1.389]`），它的目标是让**均方根 $\text{RMS}(y) \approx 1$**。
> 2. **结果不会强制落在 `[-1, 1]` 区间内**：上面的 `1.389` 就大于 `1`（最大理论上可达 $\sqrt{D}$）。归一化是为了控制向量整体能量尺度，而非硬截断数值区间。
> 3. **实现时千万别漏乘原向量 $x$**：`torch.rsqrt(...)` 算出的只是标量系数 $\frac{1}{\text{RMS}(x)}$，必须用 `x * torch.rsqrt(...)` 才能保留原向量的方向特征！

---

## 4. MiniMind 代码实现对照

对应项目代码 `model/model.py` 中的实现：

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # 即公式中的 γ，初始化为全 1

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # 注意：必须用 x 乘上 rsqrt 缩放因子！
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 工程细节：先转 float32 算平方均值防止 FP16 下溢出，算完再转回原精度
        return self.weight * self._norm(x.float()).type_as(x)
```

> [!tip] 为什么要 `x.float()` 再 `.type_as(x)`？
> 大模型训练常使用半精度（`float16` 或 `bfloat16`）。计算 `x.pow(2)` 时，如果数值较大在 `float16` 下容易上溢变成 `Inf`（最大仅 `65504`）；先临时转为 `float32` 完成归一化，再转回原数据类型，是混合精度训练中防止 `NaN` 的关键工程技巧。

---

## 相关笔记
- 演进前身：[[Learn/LayerNorm|LayerNorm（层归一化）]]、[[Learn/BatchNorm|BatchNorm（批归一化）]]
- 高频防混对比：[[Learn/RMSNorm与Softmax双归一化辨析|RMSNorm 与 Softmax：两种“归一化”本质辨析]]
- 混合精度下的 `.float()` 全局视角：[[Learn/混合精度训练与GradScaler|混合精度训练（AMP）与 GradScaler 放大器]]
- 所在位置：[[Learn/大模型架构|大模型架构（Pre-Norm 位置说明）]]
