---
tags:
  - LLM
  - 微调
  - LoRA
  - PEFT
  - MiniMind
aliases:
  - LoRA
  - 低秩微调
  - Low-Rank Adaptation
created: 2026-12-16
---

# LoRA（低秩自适应微调）：原理、初始化玄机与代码实现

> [!abstract] 一句话核心
> **LoRA（Low-Rank Adaptation）** 将原大模型 $100\%$ 的权重 $W_0$ **完全冻结锁死**，在线性层旁路**串联**外挂两个极薄的低秩矩阵 $A$（先降维）与 $B$（再升维），使前向输出变为 $y = W_0 x + B(A(x))$。训练时只更新这不到 $1\%$ 的外挂参数，既大幅节省训练显存、防止灾难性遗忘，又能在推理时直接合体回原矩阵实现**零额外推理延迟**。

---

## 1. 为什么小矩阵能撬动大模型？（低秩假设与参数账单）

研究者（Hu et al., 2021）发现：大模型在下游任务微调时，权重变化量 $\Delta W$ 往往具有极低的**“内在秩（Intrinsic Rank）”**——并不需要改动整张 $d \times d$ 大表里的每一个数字，用一个秩 $r \ll d$ 的窄瓶颈就能近似表达微调方向。

```mermaid
flowchart LR
    X["输入 x<br/>[B, L, d_in]"] --> W0["原线性层 W₀（冻结 ❄️）<br/>d_in → d_out"]
    X --> LA["lora_A（高斯随机初始化 🔥）<br/>降维: d_in → r"]
    LA --> LB["lora_B（全 0 初始化 🔥）<br/>升维: r → d_out"]
    W0 --> ADD(("⊕ 并联相加"))
    LB --> ADD
    ADD --> Y["输出 y = W₀x + B(A(x))<br/>[B, L, d_out]"]
```

### 以 MokioMind（`d = 512, rank = 8`）算一笔参数账：
- **原方阵线性层**（如 `q_proj`）：$512 \times 512 = \mathbf{262,144}$ 个参数；
- **外挂 LoRA（`A` + `B`）**：$(512 \times 8) + (8 \times 512) = \mathbf{8,192}$ 个参数（**单层参数压缩至原来的 $3.1\%$**）；
- **整网 8 层（挂载 `q_proj` 与 `o_proj` 共 16 个方阵）**：仅新增 **$131,072$（约 13.1 万）** 可训练参数，只占全模型 $25.83\text{M}$ 参数的 **$0.50\%$**，保存出来的 LoRA 插件文件只有几百 KB！

---

## 2. 灵魂必考题：为什么 `A` 随机初始化、`B` 全零初始化？

### 疑问：`A` 不是 0、只有 `B` 是 0，为什么第 0 步不会改变原模型输出？
关键在于分清 **“旁路内部是串联相乘，主路与旁路之间才是并联相加”**：

1. **旁路内部串联（先过 `A`，再过 `B`）**：
   设原模型主路输出 $W_0(x) = [10, 20, 30]$：
   - 第一步过非零随机矩阵 `A`：得到非零中间向量 $h = A(x) = [0.15, -0.08]$；
   - 第二步过**全零矩阵 `B`**：
     $$B(h) = [0.15, -0.08] \times \begin{bmatrix} 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix} = \mathbf{[0, 0, 0]}$$
     **任何非零数只要乘上全 0 矩阵 `B`，出来瞬间全部归零！**
2. **主路与旁路汇合相加**：
   $$y = \underbrace{[10, 20, 30]}_{W_0(x)} + \underbrace{[0, 0, 0]}_{B(A(x))} = [10, 20, 30]$$
   写成矩阵形式即 $\Delta W = B \times A = \mathbf{0} \times A = \mathbf{0}$，因此在训练第 0 步，**挂上 LoRA 后的模型与原基座输出 100% 一模一样**，不会产生随机噪声冲击原模型。

### 反向传播又是怎么“点火启动”的？
- **第 0 步求梯度**：正因为 $A \neq 0$，送入 `B` 的输入 $h = A(x) \neq 0$。根据链式法则，$\frac{\partial \mathcal{L}}{\partial B}$ 与输入 $h$ 成正比，因此 **`B` 在第 0 步立刻拿到非零梯度**！优化器迈出第一步后，**`B` 当场从 `0` 变为非 `0`**（此时 `A` 因乘了当时的 $B=0$，仅在第 0 步原地等待 1 步）。
- **第 1 步及以后**：一旦 `B` 变为非 `0`，$A$ 和 $B$ 的梯度通道全线贯通，两者开始协同更新！

| 错误初始化假设 | 会发生什么后果？ |
| :--- | :--- |
| ❌ **`A` 和 `B` 全初始化为 `0`** | 第 0 步 $h = A(x) = 0$ 且 $B = 0$，导致 $A$ 和 $B$ 的梯度**双双死锁为 `0`**，永远无法开始学习 |
| ❌ **`A` 和 `B` 全随机非零初始化** | 第 0 步 $\Delta W = B A \neq 0$，开局直接往原模型里注入随机噪声，破坏基座原有稳定分布 |
| ✅ **`A` 高斯随机 + `B` 全零初始化** | **开局零扰动保平稳，首步反向传播由 `A` 做火种瞬间唤醒 `B`** |

---

## 3. 推理零延迟特性：权重重参数化合体（Merge）

因为线性变换满足矩阵乘法分配律：
$$y = W_0 x + B A x = (W_0 + B A) x$$
- **单任务部署时**：可直接将训练好的 $B \times A$ 加回原权重矩阵 $W_{\text{new}} = W_0 + B A$，卸载掉旁路结构，**推理耗时和显存与原模型 100% 相同（零额外推理开销）**！
- **多角色并发服务时**：保持 $W_0$ 不变，按用户请求随时热插拔不同的 `lora.pth` 小插件（如“医疗专家眼镜”、“代码专家眼镜”）。

---

## 4. `model/model_lora.py` 代码关键细节备忘

对照项目中的 `model/model_lora.py`，有 3 个极易踩坑的 Python / PyTorch 工程细节：

1. **使用 `nn.Linear` 而非裸 `nn.Parameter`**：
   ```python
   self.lora_A = nn.Linear(in_features, rank, bias=False)   # 降维: in -> r
   self.lora_B = nn.Linear(rank, out_features, bias=False)  # 升维: r -> out
   ```
   `nn.Linear` 自带 `.weight` 参数与矩阵乘法 `forward` 调用；若误写成 `nn.Parameter` 则既无 `.weight` 也不可作为函数调用。
2. **动态替换 `module.forward` 时的闭包默认参数绑定技巧**：
   ```python
   original_forward = module.forward
   def forward_with_lora(x, Layer1=original_forward, Layer2=lora):
       return Layer1(x) + Layer2(x)
   module.forward = forward_with_lora  # 必须显式挂载回 module.forward！
   ```
   > [!tip] 为什么要把 `Layer1=original_forward, Layer2=lora` 写在默认参数里？
   > 因为 `apply_lora` 是在 `for` 循环里遍历所有线性层！如果不通过默认参数在定义瞬间把当前这一层的 `original_forward` 和 `lora` 锁定住，Python 闭包默认是“延迟绑定”，循环结束后所有层都会错误指向循环里**最后那一层**的 `lora`！
3. **只保存与加载外挂权重（`save_lora` / `load_lora`）**：
   遍历模型中带有 `hasattr(module, "lora")` 的层，只提取 `.lora.` 子字典存盘，因此保存下来的权重文件只有几百 KB，无需重复存储几千万参数的冻结基座。

---

## 相关笔记
- 训练全局坐标：[[Learn/大语言模型训练阶段与微调全景|大语言模型训练全景：四大成长阶段与微调手法]]
- 线性层本质：[[Learn/线性层与大模型参数本质|线性层（nn.Linear）工作原理与大模型参数记忆库本质]]
