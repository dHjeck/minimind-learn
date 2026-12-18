# MokioMind (MiniMind 从零手搓大模型学习仓库)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dHjeck/minimind-learn/blob/main/colab_train.ipynb)

从零实现一个约 **25.8M 参数** 的现代 Decoder-Only 小语言模型（RMSNorm + RoPE/YaRN + GQA + SwiGLU），并结合 Obsidian 卡片系统梳理机器学习与 NLP 底层原理。

[项目文档](docs/README.md) · [SFT 标签与基础权重加载规则](docs/core/README.md)

---

## 目录结构

```text
├── colab_train.ipynb       # Google Colab 云端一键训练与实时动态曲线工作台
├── eval.py                 # 模型推理与交互对话脚本（自动定位最新日期序号权重）
├── requirements-colab.txt  # Colab 专用轻量依赖清单（保留 Colab 原生 GPU PyTorch）
├── model/                  # 模型架构 (MokioMind) 与 BPE Tokenizer 词表
├── dataset/                # 数据集加载器 (Pretrain / SFT) 与测试语料
├── trainer/                # 预训练脚本、工具函数与 Loss/LR 双曲线实时绘图器
└── Learn/                  # Obsidian 结构化知识卡片库
```

---

## 一、在 Google Colab 上运行（推荐 `L4 GPU` / `G4 GPU`）

1. 将最新代码推送到 GitHub 后，直接点击上方 **Open in Colab** 徽章（或在 Colab 中选择 `文件 -> 打开笔记本 -> GitHub`，搜索 `dHjeck/minimind-learn` 打开 `colab_train.ipynb`）。
2. 右上角切换运行时为 **`L4 GPU`**（高性价比）或 **`G4 GPU`**（极速）。
3. 按顺序运行单元格：
   - 支持一键挂载 **Google Drive** 保存权重与断点，防止网页断连丢失进度；
   - 使用 `%run trainer/trainer_pertrain.py` 在**单元格下方原地实时动态刷新 Loss + 学习率（LR）双曲线图**；
   - 每次训练自动归档在 `out/<年月日>-<第几次>/`（含 `.pth` 权重、`loss_lr_curve.png` 双图与 `train_metrics.csv` 明细）。

> 💡 **省上传技巧**：无需把本地 8GB 数据集苦等上传到 Google Drive，可在 `colab_train.ipynb` 第 4 步直接取消注释 `wget` 命令，用 Google 机房千兆带宽几十秒直连拉取开源预训练语料到 `/content/dataset/`。

---

## 二、在本机 Windows (RTX GPU + `uv`) 上运行

```powershell
# 1. 同步虚拟环境（已自动绑定 Windows CUDA 12.8 版 PyTorch）
uv sync

# 2. 启动预训练
uv run python trainer/trainer_pertrain.py --data_path dataset/pretrain_t2t.jsonl --epochs 1 --batch_size 32 --accumulation_steps 8

# 3. 断点续训（接续同一输出目录与历史曲线）
uv run python trainer/trainer_pertrain.py --data_path dataset/pretrain_t2t.jsonl --from_resume 1

# 4. 推理与续写测试（自动加载 out/ 下最新一次训练目录的权重）
uv run python eval.py --weight pretrain
```
