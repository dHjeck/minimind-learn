# SFT 训练校验

## 决策

- SFT 的 PAD 位置始终用 `-100` 标记，保留其它助手内容与可见的结束标记。训练时完整载入基础模型，不允许缺键或多键。沿用现有断点、保存策略和 DPO 掩码。
- 规划使用 `gpt-6-astra`。当前模型列表没有 `deepseek-flash`，本次[任务卡](../subagnet/SFT-训练校验.md)的执行、验收使用 `gpt-6.3-astra`，仅涉及上述两处修复。

## 证据

- 已由程序报告，2026-12-18-2，基线 `b3bcc49` 的[缺少结束标记样本](../../test/result/latest/sft-mask-audit.log)、[正文 PAD 样本](../../test/result/latest/sft-inside-pad.log)与[权重加载结果](../../test/result/latest/sft-weights-audit.log)。
- 已由程序报告，2026-12-18-3，[修复前 4 项失败](../../test/result/latest/sft-fix-before-tests.log)，[修复后 9 项通过](../../test/result/latest/sft-fix-after-tests.log)。[数据回归](../../test/result/latest/sft-fix-data.log)和[权重加载回归](../../test/result/latest/sft-fix-weights.log)均通过。
- 已由程序报告，2026-12-18-3，[CrossHair](../../test/result/latest/sft-fix-crosshair.log) 在指定的 PAD 与结束标记组合下未发现反例。[静态检查对比](../../test/result/latest/sft-fix-static.log)无新增诊断，原有 Ruff、格式及 Pyright 问题仍在。[CodeQL 反序列化查询](../../test/result/latest/sft-fix-codeql.log)未报告问题。证据存放于本机，命令见[测试说明](../../test/result/latest/README.md)。
