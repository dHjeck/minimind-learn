# 训练数据与模型初始化

## SFT 标签

[`SFTDataset.generate_labels`](../../dataset/lm_dataset.py) 只监督助手正文和实际出现的结束标记。所有 PAD 都保留标签 `-100`，包括缺失结束标记时的尾部填充和夹在正文中的特殊符号。正文中的 PAD 不会截断后续内容。见[分词和掩码示例](../../Learn/SFT数据集与稀疏标签掩码.md)。

## 基础权重

[`init_model`](../../trainer/trainer_utils.py) 加载基础模型时要求参数键和形状匹配。缺键、多键或形状不符会在训练开始前抛出 `RuntimeError`。排查时先看日志中的权重路径，再对照异常列出的参数名检查层数、隐藏维度和词表大小。

`--from_weight none` 跳过基础权重加载。`--from_resume 1` 仍由各训练入口单独处理，若找到断点，断点中的模型状态会覆盖初始化结果。
