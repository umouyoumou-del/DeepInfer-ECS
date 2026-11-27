# MimiCat 服务端 × MimiCode：对接说明（2026-11-10）

MimiCode（`E:\MimiCode`，`src/backends/mimicat/`）通过 `deepinfer.ling3.server` 的 OpenAI 兼容接口驱动 MimiCat。
本文列出服务端为 MimiCode 新增的能力、MimiCode 侧怎么用，以及哪些行为**保持不变**（MimiCode 现有测试依赖它们）。

## 1. 不变的部分（向后兼容）

- `/health`、`/v1/models`、`/stats`、`/v1/chat/completions`（SSE、`reasoning_content`、`tool_calls`、`timings.searches`）格式不变。
- `/stats.n_ctx` 仍是 `-c` 的值（MimiCode 的 e2e 测试断言 `contextWindow === 32768`）。
- 内置 `web_search` 仍以 `"\n[web_search] <query>\n"` 推理块报告。
- 工具调用参数的首尾换行仍会被去掉（`write_file` 那边已经补回末尾换行）。

## 2. 新能力

### 2.1 10M 上下文（默认开启，`--no-long-context` 关闭）

对话超过上下文窗口时，服务端不再返回 `exceed_context_size_error`，而是：

- 保留系统提示 + 最近的消息（窗口起点按半个窗口的步长移动，前缀长期不变，KV 缓存持续命中）；
- 更早的消息（以及超长消息的中间部分，比如一次 `read_file` 读回的大文件）进入**按会话存储的全文索引**；
- 针对最后一条用户消息检索出的旧内容，以一条系统消息插在它后面（带消息序号）；
- “X 出现了几次”按全文精确计数；“总结全部对话”给出覆盖全文的均匀摘录；
- **agent 模式**（请求带 `tools`）下额外提供 `context_search` / `context_read` 两个工具，由服务端执行（和 `web_search` 一样不回到客户端），
  推理流里会出现 `"\n[context_search] <query>\n"` 这样的标记。

上限 `--longctx-capacity`（默认 10,000,000 tokens）。CPU 干跑（9.99M tokens、28,435 条消息）：7/7 个埋点全部召回，首个请求（建索引）27 s，之后每个请求约 1.2 s 的额外开销。

**MimiCode 侧建议**：

1. 请求里带上 `conversation_id: <会话 id>`。不带时服务端按“系统提示之后的前两条消息”区分会话，同样开头的两个会话会共用一个索引（结果正确，但会反复截断重建）。
2. `/stats` 新增 `n_ctx_long`（容量）和 `longctx`（窗口、召回预算、最近一次的统计）。上下文用量条可以继续用 `usage.prompt_tokens / n_ctx`（实际送进模型的 token），
   需要显示“整段对话多长”时用响应里的 `timings.longctx.total_tokens`。
3. 自动压缩（`compactNow('auto')`）只在 `exceed_context_size_error` 时触发；开启长上下文后服务端不再报这个错，长会话不会被摘要替换掉，
   旧的文件内容和命令输出都还能通过检索拿回来。手动 `/compact` 保持可用。
4. 请求字段 `long_context: false` 可以对单个请求关闭（恢复旧的报错行为）。

### 2.2 跨会话前缀缓存

系统提示 + 工具列表（MimiCode 编程模式约 2.4K tokens）结束处的模型状态（KDA 状态 + MLA 潜向量，约 90 MiB）会存进主机内存的前缀缓存（8 个槽）。
新会话、或者多个客户端交替使用时，不再重新 prefill 这 2.4K tokens。前提是**前缀字节级一致**：MimiCode 已经把系统提示固定在会话创建时、工具顺序固定（`tools/index.ts`），这正好满足。

### 2.3 更快的 prefill

主机端专家层改为整层一次拷贝到显存（以前每组专家在主机上单线程挑选，73 token 的提示要 9.5 s）。具体提速以 S4000 上的实测为准（见评测报告）。

### 2.4 思考预算（thinking budget）

S4000 上解码约 8–10 tok/s，编程模式默认开思考时，一段 500 token 的推理就要等将近一分钟。请求里带 `thinking_budget: N`
（或 `chat_template_kwargs.thinking_budget`，服务端默认值 `--thinking-budget`，0 = 不限）后，推理写满 N 个 token 还没结束时，
服务端替模型补上 `</think>`，模型直接接着给出回答或工具调用；续写复用整段前缀缓存，几乎没有额外开销。
被截断时响应的 `timings.thinking_budget_hit` 为预算值。建议 MimiCode 的 agent 步骤用 256–512。

### 2.5 默认身份提示

`--default-system`：请求里没有系统消息时，服务端按用户语言补一句 MimiCat 的身份说明（和训练数据、MimiCode `persona.ts` 用的同一句）。
MimiCode 总是自带系统提示，不受影响；给其他 OpenAI 兼容客户端用。

### 2.6 精确的 LoRA 推理

`--adapter adapters/mimicat-v1`：int4 底座 + LoRA，和训练时的计算完全一致（不做“合并后重新量化”，那会把每个专家的 rank-4 增量大量舍入成噪声）。

## 3. MimiCode 格式的评测与训练

- `src/mimicode_tools.py`：MimiCode 10 个编程工具的 Python 镜像（同名、同 schema、同样的返回文本：`N: text`、`path:line:text`、`[exit code N]`、编辑前必须先读、`N: ` 前缀自动剥离……）。
- `src/mimicode_prompts.json`：用 tsx 从 MimiCode 源码直接导出的系统提示和工具 schema（字节级一致）。
- `src/mimicode_eval.py`：12 个带自动校验的沙箱编程任务（定位、找调用方、修测试、按描述修 bug、跨文件重命名、加参数、解释、多步功能 + 测试、无需工具、危险操作先确认、用 grep 找 TODO、git 提交）。
  模型的 bash 以无特权用户运行、写文件限制在沙箱内。
- `src/mimicode_tasks.py`：基于真实代码（Python 标准库，PSF 许可）生成可校验任务，用于拒绝采样微调（RFT）：只保留模型自己成功完成的轨迹作为第二阶段训练数据。

注意：第一阶段训练数据全部是“思考关闭”格式，而 MimiCode 编程模式默认开启思考；评测同时测两种模式。
