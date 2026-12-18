---
tags:
  - LLM
  - NLP
  - SFT
  - 数据工程
  - FunctionCalling
  - MiniMind
aliases:
  - SFTDataset
  - SFT数据集
  - 稀疏标签
  - Loss Masking
  - generate_labels
created: 2026-12-15
---

# SFT 数据集工程与稀疏标签掩码（`SFTDataset` 逐行拆解）

> [!abstract] 一句话核心
> SFT（有监督指令微调）数据处理的核心铁律是：**发给模型的考卷题面 `input_ids` 必须完整保留 `system` 和 `user`（让 Attention 看见问题），但考官手里的计分表 `labels` 必须把除 `assistant` 回复以外的位置全部填成 `-100`**。为了彻底规避 BPE 分词接缝错位并支持任意多轮对话，标准工程写法是：**先套模板拼成一整条字符串一次性分词 $\rightarrow$ 再用滑动窗口扫描起止暗号抠出回答区间**。

---

## 1. 灵魂三问：明明是分好角色的 JSON，为什么代码要“先拼串再 `while` 搜索”？

对应 `dataset/lm_dataset.py` 中的 `SFTDataset`，原始数据明明是结构清晰的 `{"conversations": [{"role": "user", ...}, {"role": "assistant", ...}]}`，却没有在遍历 JSON 时直接分段转数字，原因有三条：

1. **模型不认识 JSON 括号，必须先套剧本模板（`apply_chat_template`）**：
   模型预训练只读过连续文本，必须先把 JSON 渲染成带 `<|im_start|>user\n...<|im_end|>\n` 剧本暗号的一整段纯文本，并完成全局清洗（如剔除多余的空 `<think></think>` 块）。
2. **避开 NLP BPE 分词器的“接缝粘连陷阱”**：
   在 BPE 分词中，**“整段话一次性分词” $\neq$ “每小段单独分词再把 ID 拼起来”**（交界处的换行符 `\n`、空格极易与相邻字符合并成不同 token）。一旦接缝处错位 **1 格**，后面整句预测目标全乱。因此最安全的铁律是：**整场对话一次性 `tokenize` 成唯一确定的 `input_ids`，再在数字数组上定位 `assistant`**。
3. **一个 `while` 循环通吃任意多轮对话**：
   不管一条样本里有 1 轮还是 8 轮来回问答，滑动窗口从头扫到尾就能把每一段 `assistant` 回答精准抠出来开绿灯。

---

## 2. 图解 `generate_labels`：滑动窗口是怎么抠出答案的？

预先将两个固定边界暗号转成小列表（“透明取景框”）：
- **开口暗号 `self.bos_id`**：`tokenizer("<|im_start|>assistant\n")` $\rightarrow$ 假设为 3 连号 `[1, 501, 12]`
- **闭嘴暗号 `self.eos_id`**：`tokenizer("<|im_end|>\n")` $\rightarrow$ 假设为 2 连号 `[2, 12]`

以 `user: "1+1="` $\rightarrow$ `assistant: "2"` 为例，观察 `input_ids` 与 `labels` 的精确对齐：

```text
位置下标:    0            1     2    3     4          5    6            7          8    9    10         11   12
对应的词:  [<|im_start|>, user, \n,  1+1=, <|im_end|>,\n, <|im_start|>, assistant, \n,  2,   <|im_end|>,\n,  <pad>]
input_ids: [ 1,           320,  12,  889,  2,         12,  1,           501,       12,  17,  2,         12,  0    ]
                                                           └──── 匹配到 bos_id! ────┘        └─ 匹配到 eos_id ─┘
                                                                                        ▲                    ▲
                                                                                      start               end
① 初始全涂 -100:
labels初态:[-100,        -100, -100,-100, -100,      -100,-100,        -100,      -100,-100,-100,      -100,-100  ]

② 将 [start, end) 区间内非 PAD 的位置抄回真实 ID
labels终态:[-100,        -100, -100,-100, -100,      -100,-100,        -100,      -100, 17,  2,         12, -100  ]
```

### 标签扫描的三个边界
1. **起始标记的长度由分词器决定。** [`generate_labels`](../dataset/lm_dataset.py) 用 `len(self.bos_id)` 个连续 ID 比对回复开头。图中的 3 个 ID 是示意值。
2. **“去头留尾”原则**：
   - **为什么跳过 `bos_id` 开头（保持 `-100`）？** 真实聊天推理时，`<|im_start|>assistant\n` 是由代码自动拼在末尾引导模型开口的，无需模型预测；且结合 [[Learn/交叉熵损失函数|Shift-by-1 错位一位预测]]，模型读到位置 `8`（`\n`）时预测的下一个位置 `9` 恰好就是回答的第一个字 `"2"`（`17`）！
   - **为什么必须保留 `eos_id` 结尾（计入 Loss）？** 模型说完 `"2"` 后必须学会主动吐出 `<|im_end|>` 踩刹车，否则聊天时永远停不下来。
3. **每个 PAD 的标签都保留为 `-100`。** 找到完整结束标记时，`end` 指向标记之后的位置。缺少结束标记时，扫描到实际输入长度和 `max_length` 中较小的边界，保留截断前的有效正文。

> [!example] 为什么不能遇到第一个 PAD 就停止？
> 本项目的 `<|endoftext|>` 是 PAD（ID 0）。如果回答是 `北京<|endoftext|>是首都。`，只跳过中间的 0，后面的「是首都。」和实际出现的结束标记仍参与训练。`attention_mask` 控制注意力能读哪些位置，[交叉熵](../model/model.py)需要靠 `labels == -100` 排除这些预测目标。

---

## 3. 代码里的 3 个关键语法与数据工程细节

### ① `tools` 提取与 Function Calling 工具调用（第 160~183 行）
- **PyArrow JSON 反序列化兼容（`sft_t2t` 实战踩坑修复）**：由于 HuggingFace `datasets` 底层的 PyArrow 要求列结构严格对齐，真实 `sft_t2t` 数据集常把异构嵌套的 `system.tools`（或旧版 `functions`）以及 `assistant.tool_calls` 序列化成了 **JSON 字符串**。若直接原样丢给 Jinja2 `chat_template`，模板 `{% for tool in tools %}` 会把字符串拆成单个字符遍历导致 `UndefinedError` 崩溃！因此需先判断 `isinstance(..., str)` 并用 `json.loads(...)` 还原回 Python 列表（无 `tool_calls` 时及时 `.pop` 清理空字段）。
- **业务作用**：HuggingFace 的 `apply_chat_template` 默认只读 `role` 和 `content`。把第 0 条 `system` 里夹带的工具列表掏出来传给专用参数 `tools=tools`，才能激活 `tokenizer_config.json` 模板里的 `{%- if tools %}` 分支，在 `system` 开头印上 `<tools>...</tools>` 工具说明书（同样被标为 `-100` 只读不背），教会模型在 `assistant` 里按 `<tool_call>` JSON 格式调用外部工具。

### ② 超长截断 `[:max_length]` 与补齐 `[pad] * 差额`（`SFTDataset.__getitem__`）
- **列表乘法补齐巧思**：`[pad_id] * (max_length - len(input_ids))` 利用 Python 列表乘整数 `N` 重复元素的特性——短了就自动复制对应个数的 `<pad>`，刚好满员就乘 `0` 变空列表 `[]`，无需写 `if` 即可保证所有样本严格等长（才能在 `DataLoader` 里叠成 `[B, L]` 矩阵）。
- **数据工程铁律（Pretrain vs SFT 截断差异）**：
  - `[:max_length]` 是防单条超长脏数据撑爆 $L \times L$ 注意力显存的**断头铡保险丝**，切掉的后半截确实直接丢弃；
  - **为什么 SFT 不能像预训练那样把切掉的后半截当成下一条新样本？** 预训练读长篇小说可以按段切块复用（Chunking）；但 SFT 一旦拦腰切断，后半截里**丢失了开头的 `user` 提问（没了题面）**，只喂半截没头没尾的回答会把逻辑训坏！因此工业界做 SFT 通常直接调大窗口或离线剔除超长样本，宁缺毋滥。

### ③ `attention_mask` 三步构造与“双掩码分工”
`(torch.tensor(input_ids) != pad_id).long()` 先转张量逐元素比对出 `[True, ..., False]`，再用 `.long()` 转成 **`[1, 1, ..., 0, 0]`**。注意区分两套掩码的不同管辖范围：

| 掩码名称 | 标记方式 | 管辖的模块 | 物理职责 |
| :--- | :---: | :--- | :--- |
| **`attention_mask`** | 真词为 `1`，`<pad>` 为 `0` | 中间每一层 **[[Learn/Self-Attention缩放点积注意力\|Attention]]** | 在 `(1 - mask) * -1e9` 中把末尾 `<pad>` 打成 $-\infty$，算上下文时不理睬填充符 |
| **`labels` 标签掩码** | `assistant` 回答为真值，其余全为 **`-100`** | 最末尾出口 **[[Learn/交叉熵损失函数\|CrossEntropyLoss]]** | 批改考卷时跳过 `system`、`user` 提问与 `<pad>`，只对回答与结束符算梯度 |

---

## 相关笔记
- 训练四阶段宏观定位：[[Learn/大语言模型训练阶段与微调全景|大语言模型训练全景：四大成长阶段与微调手法]]
- `-100` 与错位一位算误差：[[Learn/交叉熵损失函数|交叉熵损失函数（Cross-Entropy Loss）]]
- 注意力层如何消费 `attention_mask`：[[Learn/Self-Attention缩放点积注意力|Self-Attention（缩放点积注意力与因果掩码）]]
