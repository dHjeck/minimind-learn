# SFT 训练校验

已完成 · [里程碑与证据](../working/SFT-训练校验.md)

分派前有 0 个下属 worker，计入主会话的集成工作后，本次新增 1 个，合计 2 个。可用模型列表缺少 deepseek-flash，本卡验收与执行均使用 gpt-6.3-astra，替代仅涉及本卡的代码修改和检查。

- 输入与输出限于 `dataset/lm_dataset.py` 的 SFT 标签和 `trainer/trainer_utils.py` 的初始权重加载。保持教学注释准确，禁止整文件格式化、提交或操作训练现场。
- 验收时检查右侧及正文中的 PAD 均不参与监督，保留有效正文、EOS 和换行，覆盖多轮、截断与边界。严格加载应拒绝缺键、多键和形状不匹配，保留正常加载和 `none` 分支。
- 按项目规范及 program-analysis-checks 执行 Ruff、格式诊断、Pyright 和 CPU 功能回归。主会话汇总命令、版本、退出状态与本地测试证据。

已由程序报告，[CPU 回归](../../test/result/latest/sft-worker/unittest.log) 9 项通过，[换行检查](../../test/result/latest/sft-worker/eol.log) 正常。静态检查结果及原有问题见[里程碑记录](../working/SFT-训练校验.md)。
