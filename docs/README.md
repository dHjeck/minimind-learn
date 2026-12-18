# 项目文档

- [训练数据与模型初始化](core/README.md)说明 SFT 标签和基础权重加载的约束。
- [RoPE 与多头注意力](rope-and-multi-head-attention.md)记录位置编码和注意力公式。
- [开发规划](todolist.md)关联[里程碑记录](working/README.md)与[任务卡](subagnet/README.md)。

## 修改历史

- 2026-12-18 · [SFT 训练校验](working/SFT-训练校验.md)修正助手回复中 PAD 误计入损失的问题，并在基础权重与模型结构不符时中止初始化，避免缺失参数沿用随机初值。
