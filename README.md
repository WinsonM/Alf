# Alf

Alf 是面向 macOS 的个人智能助手。常驻服务统一接入桌面客户端、网页、HTTP、iMessage 和 Telegram。主模型负责对话决策，工具层负责授权与执行，记忆系统负责持久化、检索和来源追溯。

[系统架构](#系统架构) · [Agent 对话循环](#agent-对话循环) · [记忆循环](#记忆循环) · [记忆沉淀](#记忆沉淀) · [统一检索](#统一检索) · [知识图谱](#知识图谱) · [后台调度](#后台调度) · [部署与配置](#部署与配置) · [测试与诊断](#测试与诊断)

> **版本范围**　本文描述开发版，默认主模型为 `deepseek-v4-pro`，SQLite 架构版本为 `5`。公开代码基线 [`0cc2f61`](https://github.com/WinsonM/Alf/tree/0cc2f610f57cbbb4e692ff089609c5b03f762d31) 默认使用 Flash，架构版本为 `1`，尚未包含 `memory_edges` 和 `facts.saved_by`。源码链接指向两版共有的模块，开发版新增文件仅标注路径。数据库版本由 [`SCHEMA_VERSION`](alf/storage/db.py) 标识。

## 系统架构

系统按触发方式和执行时序划分为三条路径。对话请求同步完成决策、工具执行与回复校验。回复后的工作线程负责抽取事实和整理记忆。心跳调度器独立执行周期任务。三条路径共享 SQLite 数据库和本地配置。

```mermaid
flowchart TB
    Input["客户端与消息渠道"] -->|Turn| Agent["ChatAgent.handle"]
    Agent -->|记录输入| DB[("SQLite")]
    Agent --> Context["上下文组装"]
    DB --> Context
    Files["本地记忆目录"] --> Context
    Context --> Loop["WorkLoop"]
    Loop -->|工具请求| Registry["ToolRegistry"]
    Registry -->|执行结果| Loop
    Registry <-->|读写| DB
    Registry <--> Services["本机工具与外部服务"]
    Loop -->|已校验回复| Output["记录回复并交付"]
    Output --> Post["异步记忆整理"]
    Post --> DB
    Post --> Files
    Clock["Heartbeat"] <--> DB
    Clock -->|定时投递| Input
```

[常驻服务](alf/runtime/server.py)通过 `handle_turn` 接收各渠道的 `Turn`，使用 `turn_lock` 串行处理对话。回复后的任务由单个工作线程按提交顺序执行，使用独立的数据库连接。下一轮请求可以读取已提交的原始消息，此时上一轮的事实抽取和文件同步可能尚未完成。

| 组件 | 职责 | 实现 |
| --- | --- | --- |
| 对话执行 | 组装上下文、调用主模型、管理循环状态与终止条件 | [ChatAgent](alf/agent/chat.py) · [WorkLoop](alf/agent/work_loop.py) |
| 工具执行 | 生成工具定义、检查权限、执行操作、记录回执 | [工具注册表](alf/tools/registry.py) · [回复校验](alf/agent/verify.py) |
| 模型调用 | 按任务分配模型，独立核验授权、证据归属与发送时机 | [模型配置](alf/models/llm.py) · [结构化判断](alf/models/decide.py) · [证据核验](alf/models/judgement.py) |
| 记忆管理 | 保留消息与事实版本、维护索引、组织检索结果 | [数据库](alf/storage/db.py) · [记忆模块](alf/memory/) · [记忆工具](alf/tools/memory.py) |
| 后台调度 | 管理执行周期、任务状态与消息投递 | [心跳调度器](alf/scheduler/heartbeat.py) · [任务注册](alf/scheduler/jobs.py) |

### 多模态输入

Alf.app 与本机网页共享对话记录。语音由本地 Whisper 转写，朗读由 macOS 完成。客户端支持编辑转写、连续对话和中断朗读。图片输入每次最多 3 张，每张上限 10 MB。

默认使用 Pro 时，Flash 处理压缩图片与本轮问题，主模型接收文字观察。图片摘要保存在 `episode_images`，历史图片通过 `read_photo` 按需读取。图片、网页、邮件和录音保留各自来源，涉及外部操作时需独立核验用户授权。

## Agent 对话循环

### 初始化与上下文

[`ChatAgent.handle`](alf/agent/chat.py) 读取用户偏好与时区，将输入写入 `episodes`，检查待确认操作，并处理过期事实和约定。每轮创建独立的 `Changes` 对象，在工具执行与回复校验之间传递执行状态、草稿、检索结果和证据。

普通文本请求直接进入主模型，不经过前置意图分类。主模型从首次决策起即可访问当前可用工具的完整参数定义。独立核验默认使用 `deepseek-flash`，按需调用，核验请求不开放业务工具。

| 输入 | 内容与限制 |
| --- | --- |
| 系统提示 | [通用规则](alf/prompts/rules.md)、核心人设、表达偏好和能力开关。完整人设通过 `read_persona` 按需读取 |
| [工作上下文](alf/agent/chat_context.py) | 当前消息、时间、位置、用户索引、前 5 项待办、有效约定、待确认提议和邮件草稿 |
| 近期对话 | 过去 24 小时内最近 16 条时间线记录，按对话间隔标注时间。可附带近期摘要、图片说明和一小时内的搜索结果 |
| 相关记忆 | 最多 5 条核心事实、4 条主题匹配，以及相关经历、未完成事项、印象与主题笔记 |
| 操作知识 | `read_skill` 按需读取操作手册和已索引的经验。读取权限与工具执行权限分别控制 |

### 决策与终止条件

```mermaid
flowchart TD
    Start["上下文与工具定义"] --> Budget{"剩余决策步数"}
    Budget -->|大于零| Model["主模型决策"]
    Model -->|工具调用| Run["按顺序校验并执行"]
    Run --> Results["按调用编号追加工具结果"]
    Results --> Budget
    Model -->|空响应| Retry["追加重试提示"]
    Retry --> Budget
    Model -->|回复或澄清请求| Check{"回执与证据校验"}
    Check -->|通过| Done["保存并交付回复"]
    Check -->|首次失败且有剩余步数| Revise["追加校验反馈"]
    Revise --> Budget
    Check -->|关键声明无法核实| Stop["保留已确认结果，说明未确认部分"]
    Budget -->|耗尽| Stop
```

[`WorkLoop.run`](alf/agent/work_loop.py) 每轮最多执行 **5 次主循环决策**。空响应重试和校验后的修订占用同一预算。单步可以请求多个工具。工具内部核验、可选的语气复核和后台任务单独计数。

1. **决策**　每一步根据当前配置生成可用工具列表。仅在用户输入包含文字或语音转写时开放工具。纯附件请求可进行视觉理解。
2. **执行**　主模型返回 `tool_calls` 后，服务将请求追加至消息历史，按顺序调用 `ToolRegistry.run`，重新检查可用性、参数、目标和授权。
3. **结果回传**　程序将每项结果序列化为 JSON，使用 `role=tool` 和对应的 `tool_call_id` 追加至消息历史，供下一步决策使用。单项 `forget_memory` 成功且满足 `receipt_only` 条件时，可直接返回程序回执。
4. **校验与修订**　程序解析草稿中的提议和完成声明，核对执行回执、检索来源与原话证据。预算允许时可修订一次。修订期间，已成功且工具名和参数完全相同的写操作复用本轮结果。
5. **交付**　可选的语气复核只处理已核实的草稿，不开放工具，改写后重新校验。服务持久化回执、回复及待确认状态，向渠道交付后再提交后台任务。

整轮对话不具备事务原子性。预算耗尽或后续步骤失败时，已成功的操作仍然有效。结果复用仅覆盖本轮修订阶段，不提供跨轮幂等保证。

### 工具执行与授权

[工具注册表](alf/tools/registry.py)统一管理工具描述、参数定义、可用性检查和处理函数。执行前钩子可以拒绝调用、要求确认或改写参数。处理函数返回后，程序运行执行后钩子并更新 `Changes.trace`，供本轮处理和后续经验提炼使用。

| 能力 | 执行约束 |
| --- | --- |
| [提醒与日历](alf/agenda/) | `list_agenda` 查询状态。提醒变更需核对目标及变更内容。Alf 提醒、Apple 提醒和日历事件由各自工具写入 |
| [邮件](alf/connectors/) | 查询、读取、起草、发送和丢弃草稿分别执行。[发送操作](alf/tools/mail.py)要求已展示目标草稿并取得用户明确授权 |
| [联网检索](alf/tools/search.py) | 主模型选择 `web_search`。默认配置下由 Flash 调用 `deepseek_web_search` 或 `deepseek_read_url`，将检索材料与来源返回 Pro。查询条件变化或要求刷新时重新检索 |
| [个人设置与约定](alf/companion/) | [个人规则](alf/memory/lessons.py)按适用范围保存，规则提议需确认。约定单独记录承诺主体及履行状态 |
| [本机执行](alf/tools/local_exec.py)与 [MCP](alf/mcp/client.py) | Python 和 Shell 受执行策略、工作目录、超时及输出限制。MCP 仅连接已配置的服务 |

开发版 `alf/agent/actions.py` 通过 `pending_actions` 将提议关联到同一渠道、30 分钟内紧邻的下一条答复。拒绝或转移话题也会结束该提议的等待状态。提议本身不授予执行权限。

对于未标记为本地只读的工具，`action_receipts` 记录轮次、顺序、工具、目标与状态。状态包括 `success`、`pending`、`failed` 和 `unknown`。结果未知时，重试前需核实业务状态。

## 记忆循环

**记忆循环（Circulate）** 指消息记录、事实抽取、索引更新、检索和修订的完整生命周期。该流程由对话服务、记忆模块和调度器共同实现，无独立的 Circulate 服务。

SQLite 保存原始消息、事实版本及检索索引。知识图谱通过事实编号关联实体，文件系统保存可读笔记、状态与归档。系统通过 `episodes.id` 追溯消息来源，通过 `facts.id` 追踪事实版本与实体关联。

```mermaid
flowchart TB
    Msg["用户输入"] --> Raw[("episodes · 消息时间线")]
    Raw -->|显式写入或后台抽取| Write["Memory.write"]
    Write --> Facts[("facts · 事实版本")]
    Facts --> Edges["memory_edges · 实体关联"]
    Facts --> Notes["用户索引与主题笔记"]
    Raw --> Derived["摘要与印象"]
    Raw --> Search["全文与向量检索"]
    Facts --> Search
    Search -->|直接命中| Recall["recall"]
    Edges -->|关联扩展| Recall
    Raw -->|原话核验| Recall
    Derived -->|周摘要与印象| Recall
    Notes --> Context["上下文组装"]
    Context --> Agent["主模型"]
    Agent -->|按需检索| Recall
    Recall -->|按来源分组| Agent
    Agent -->|后续交互与修订| Msg
```

### SQLite 数据模型

默认数据库路径为 `data/alf.db`。[存储层](alf/storage/db.py)分别管理原始消息、结构化记录、派生信息和业务状态。

| 数据类别 | 表或字段 | 关联与约束 |
| --- | --- | --- |
| 消息时间线 | `episodes`、`episode_images` | 保存角色、消息类型、时间、渠道、输入方式、正文及图片关联。用户聊天原话须满足 `role=user` 且 `kind=chat` |
| 事实与经历 | `facts`、`shared_exchanges` | `source_episode` 指向来源消息。`category=moment` 标识经历，`ours` 标识共同经历，可保留双方对话片段 |
| 版本与有效期 | `valid_from`、`valid_to`、`expires_at`、`superseded_by` | 旧版本指向替代记录。`recorded_at` 表示入库时间，事件发生时间需由内容或来源确定 |
| 人物印象 | `impressions` | 保存推断、印证天数及多条证据。证据包含消息编号、时间和摘录 |
| 检索索引 | `chunks`、`*_fts`、`embeddings`、`memory_edges` | 按记录类型与编号定位文本和向量，按事实编号扩展实体关联 |
| 时间摘要 | `memory_compactions` | 保存日摘要、周摘要、重要度、召回次数和淡出时间 |
| 业务状态 | `reminders`、`pacts`、`email_drafts`、`pending_actions`、`action_receipts` | 业务表记录当前状态，执行回执记录操作结果。记忆与待确认提议不能证明操作已完成 |

### 混合记忆目录

[混合记忆](alf/memory/hybrid.py)默认使用 `data/memory/`。[`consolidate_turn`](alf/memory/consolidator.py) 根据 `source_episode` 查询本轮仍然有效的事实，按类别更新文件。部分显式写入在工具返回前同步，其余更新由回复后任务完成。文件与数据库之间存在同步延迟。

| 路径 | 内容与用途 |
| --- | --- |
| `agent_persona.md`、`INDEX.md` | 分别保存助手人设与用户核心索引。用户索引上限为 600 字 |
| `domains/*.md` | 按主题整理偏好、项目和人物关系。普通主题条目保留事实编号，支持版本更新。共同经历通过独立路径召回 |
| `state/active_tasks.json` | 从数据库同步待办、日程和周期提醒。实际变更由业务工具执行 |
| `state/pending_threads.json` | 跟踪未确认意图的激活与关闭状态，不自动创建提醒 |
| `state/relation_graph.json` | 记录联系人、互动基线和近期变化，与 `domains/relationships.md` 共同提供关系背景 |
| `logs/YYYY-MM.jsonl` | 按月归档对话并保留消息编号，供历史检索使用 |
| `milestones.md` | 持久化重要事件，固定存放在数据目录的 `memory/` 子目录下 |

[联想模块](alf/memory/associative.py)结合当前输入、近期对话、关键词及可选的本地向量选择上下文。每轮最多加载一份主题正文，截取 480 字，同时检查未完成事项和关系变化。历史细节检索最多补充 3 个片段。该模块只筛选上下文，工具选择由主模型完成。

## 记忆沉淀

### 写入与整理

主模型可以在对话中调用 `remember` 同步写入。启用 `memory.auto` 后，[后台抽取器](alf/memory/extract.py)在回复后分析本轮用户消息。两条路径共用 [`Memory.write`](alf/memory/store.py) 处理去重、版本变更和索引维护。

1. **提取候选**　`memory.extract` 读取本轮输入、已有主题、执行回执及最多四行前文。前文仅用于解析指代。程序最多检查 5 条候选，要求摘录可在本轮输入中定位，并排除已有约定覆盖或本轮已写入的内容。
2. **核验主体**　第三方转述按 `relationship` 保存，人物名称或称谓必须同时出现在事实和原话中。用户本人的 `preference` 需通过独立证据核验。低置信度语音记录标记为 `needs_confirmation`。
3. **比对现有事实**　通过主体、主题和细项 `slot` 定位当前值，重复内容去重，不同细项独立保存。其他相近记录由判断模型评估关联性。若模型判断需要替换相近记录，程序会再次核验两条记录是否指向同一事项。归属不确定时可保留多条记录。
4. **提交事务**　在同一 SQLite 事务内插入新事实、关闭被替代的版本并更新全文索引与实体关联。旧记录通过 `superseded_by` 指向新版本。
5. **同步文件**　整理器追加月度日志，更新索引、主题笔记、任务状态、未完成事项和关系观察。未初始化混合记忆目录时跳过文件整理。

关闭 `memory.auto` 会停用自动抽取、定时归纳和摘要压缩。原始消息记录、显式写入以及已启用的混合记忆同步仍可执行。

### 版本管理与失效

- **状态变更**　[版本回溯](alf/memory/transitions.py)沿现行事实的版本链检查原始消息。只有证据支持实际变化时，`recall` 才在 `changes` 中返回前后状态及来源。
- **记录纠正**　`update_memory` 核对目标与主体。版本回溯排除录入错误、推测性陈述及缺乏证据的变更。
- **关闭与遗忘**　事实被替换、到期关闭或通过 `forget_memory` 停用时，触发器 `memory_close` 删除对应的图谱边。逻辑关闭不会清除原始消息、月度日志或已有备份。

### 派生记忆与保留策略

| 类型 | 生成与保留规则 |
| --- | --- |
| 经历 | 从对话中归纳事件，核对来源后以 `category=moment`、`saved_by=summary` 写入。助手自述另存于 `persona_notes` |
| [人物印象](alf/companion/impressions.py) | 当日至少有 5 条用户消息时启动归纳。至少两个不同日期的证据支持后形成印象，自动写入标记为 `nightly`。每条最多保留 8 条证据。未形成的候选约 14 天后清理，已形成的印象超过 45 天未获新证据时退出日常上下文 |
| [日摘要](alf/memory/compaction.py) | 当天最近 64 条时间线记录暂不压缩，窗口外新增记录累计达到 8 条时增量整理。该窗口独立于主模型的 16 条对话上下文限制 |
| 周摘要与重要事件 | 达到 3 天的日摘要合并为周摘要。普通周摘要基础保留期为 30 天，每次召回延长 7 天。重要度达到 8 的周摘要免于常规淡出，重要事件可另存至 `milestones.md`。摘要淡出不删除原始时间线 |
| [操作经验](alf/memory/skills_store.py) | 从成功的多步操作或通用执行器调用中提炼可复用方法，保存至 `data/skills/` 并建立索引。上下文提供匹配的标题与标识，主模型按需读取正文 |

## 统一检索

[`recall(query)`](alf/tools/memory.py) 以 `query` 为唯一输入，统一检索事实、用户原话和派生记忆。调用方无需预先指定来源类型。返回结构保留来源、主体、写入方式和关联路径，供主模型判断证据的适用范围。

### 检索与排序

1. **原话检索**　[检索器](alf/memory/retrieve.py)查询 `episodes_fts`，默认最多返回 6 条本轮之前的用户聊天消息。按消息编号排除当前提问，保留同一片段内更早的发言。
2. **事实召回**　合并相关共同经历、主题匹配结果及混合检索排名前 8 的事实，按事实编号去重。关键词检索使用 [FTS5 中文二元组](alf/storage/fts.py)和 BM25，语义检索使用[本地嵌入模型](alf/memory/embed.py)计算的向量。
3. **排名融合**　两路各取最多 30 条候选，采用加权倒数排名融合（RRF）。有语义结果时，得分为 `0.5 / (40 + 文字排名) + 1 / (40 + 语义排名)`，未命中的分量为零。向量不可用时仅按文字排名检索。
4. **关联扩展**　从直接命中的事实出发，沿知识图谱中的共享实体查找关联事实。扩展结果追加到直接命中之后，通过 `via` 保留路径信息。
5. **上下文补充**　检索对话片段、主题笔记、版本变化、人物印象、周摘要及可用的邮件和录音索引。相邻用户消息合并为 `chunks` 时，间隔不超过 10 分钟，合并后最多 12 条、合计不超过 400 字。
6. **来源回查**　根据事实和历史版本的来源编号补查原文，合并印象证据，按消息编号去重。检索结果受数量和长度限制，事实记录可能缺少可直接引用的原文。

### 返回字段

| 字段 | 数据语义 |
| --- | --- |
| `memories` | 结构化事实、经历和主题笔记。关联扩展结果附带 `via` |
| `user_quotes` | 经回查的用户消息，包含编号、发言人、日期、输入方式和正文。单条最多 400 字，截断时附带 `truncated`。`voice` 表示语音转写 |
| `said_before` | 历史对话片段，可能合并多次发言。逐字引用以 `user_quotes` 为准 |
| `impressions` | 按关键词或印象编号检索的推断与手动编辑记录。最多返回 2 条，每条最多关联 3 条可核验的依据 |
| `changes` | 经证据核验的前后状态、记录时间和来源编号 |
| `weekly_summaries`、`emails`、`heard`、`events` | 周摘要、来信、录音转写和整理出的事件。外部材料不能作为用户授权 |

### 来源与归属

| 维度 | 字段 | 约束 |
| --- | --- | --- |
| 发言人与事实主体 | `speaker`、`subject` | 发言人由原消息确定。主体表示事实所指对象，空值表示未标明。同一消息可支持不同主体的多条事实 |
| 写入方式 | `saved_by` | 区分显式写入 `remember`、自动抽取 `extract`、纠正 `correction`、手动编辑 `user_edit` 和定时归纳 `summary`、`nightly`。缺失时保留 `unknown`。该字段不表示可信度 |
| 材料类型 | `source_kind` | 根据记录类型和可回查的证据区分用户聊天 `user_chat`、第三方转述 `user_reported`、手动编辑 `user_edit`、派生记录 `derived`、一般记录 `record`、笔记 `note` 和印象 `impression` |
| 单条证据 | `source_episode`、`quote` | 来源编号对应 `user_quotes.id`。仅当摘录与原消息匹配时返回 `quote` |
| 多条证据 | `source_episodes` | 印象可关联多条用户消息。程序逐条核对编号、角色、消息类型、时间和摘录。撤回后停止使用，手动改写后不沿用原证据支持新结论 |

[证据核验](alf/prompts/judge_evidence.md)检查回复中的原话引用和偏好归属。证据不足时可要求补查或撤回相关声明。用户转述的第三方信息以用户为发言人，以第三方为事实主体。人物印象仅用于解释推断，不能作为用户明确表达偏好的依据。

## 知识图谱

### 存储结构与索引维护

开发版 `alf/memory/graph.py` 在现有 SQLite 数据库内实现事实与实体的关联。`memory_edges(fact_id, kind, name, role)` 以 `(fact_id, kind, name)` 为主键。`memory_entities` 是按 `(kind, name)` 去重的视图。正文、有效期和版本链统一保存在 `facts`。

- [`index_fact_links`](alf/storage/db.py) 将 `subject`、`topic`、`slot` 分别映射为 `person`、`topic`、`item` 类型的实体。
- `link_mentions` 最多检查 6 个候选实体。人物、项目、事件或地点的名称必须同时出现在事实正文与来源用户消息中。`role=mention` 仅表示提及关系。
- 从架构版本 4 之前的数据库升级时，系统仅依据已有结构化字段补建关联，不向模型重发历史对话。版本 5 为事实与印象增加 `saved_by` 字段。

### 关联遍历

`related` 以最多 8 个直接命中为起点，最多遍历 2 跳，补充总计不超过 5 条事实。每一跳通过类型与名称相同的共享实体，从一条事实到达另一条事实。遍历排除已关闭、已过期、待确认及反馈类记录，并按事实编号去重。

| 实体类型 | 遍历规则 |
| --- | --- |
| 人物 `person`、项目 `project`、事件 `event` | 允许继续扩展至下一跳 |
| 地点 `place` | 仅允许第一跳，不继续扩展 |
| 主题 `topic` | 同主体可直接关联。跨主体时，主题名至少包含两个字符且须在两条来源消息中均有记录。命中后不继续扩展 |
| 细项 `item` | 仅参与索引，不参与关联遍历 |

`via.id` 指向上一条事实，`via.kind` 和 `via.name` 标识共享实体。路径用于解释召回依据，事实归属仍需通过 `subject` 和 `source_episode` 核验。同类型的同名实体可能产生歧义，图谱不自动合并身份。

### 事实关联与人物关系

| 维度 | SQLite `memory_edges` | 文件 `state/relation_graph.json` |
| --- | --- | --- |
| 数据范围 | 事实、经历与共享实体 | 联系人、互动基线及近期变化 |
| 更新机制 | 事实写入、实体提及校验、版本关闭 | 回复后整理联系人信息及互动观察 |
| 读取时机 | `recall` 执行时扩展直接命中 | 组装工作上下文时匹配相关联系人 |
| 证据边界 | 关联路径仅用于检索，结论依据事实与原始消息 | 关系观察提供背景，保留推断属性 |

## 后台调度

[常驻服务](alf/runtime/server.py)将心跳任务分配至三个线程。快速任务线程处理到期提醒、提醒后跟进和日历预警，录音线程负责音频处理，其余任务由常规后台线程调度。调度进度保存在 `job_state`，任务注册受模型配置、连接器与功能开关控制。

| 触发条件 | 任务 |
| --- | --- |
| 每 120 秒 | 增量更新检索索引。启用语义检索后，按记录类型、编号、模型和内容哈希识别待更新向量，分批计算 |
| 记忆汇总时间前 10 分钟 | 归纳当日经历 |
| 记忆汇总时间前 5 分钟 | 生成或更新人物印象 |
| 每天 03:30 | 补充前一日摘要、合并周摘要、处理摘要淡出 |
| 业务轮询 | 检查到期事项、同步日历和接收邮件。[邮件任务](alf/scheduler/mail_jobs.py)根据内容与相关记忆决定即时通知、延后汇总或跳过 |
| 主动联系检查 | 根据安静时段、发送间隔、当日次数和近期互动决定是否生成候选消息 |

[主动消息](alf/scheduler/proactive.py)在发送前核验时机、重复情况和跟进状态。涉及用户偏好时，[归属核验](alf/prompts/judge_sharing.md)要求原话支持。证据不足或校验失败时跳过发送。到期提醒依据业务状态独立投递。

## 部署与配置

运行环境为 macOS、Python 3.11 或更高版本及 `uv`。在仓库根目录执行安装与启动命令。`cp -n` 保留已有配置。

```bash
uv sync
cp -n .env.example .env
uv run alf serve
```

通过[本机聊天页](http://127.0.0.1:8765)的设置页面配置 DeepSeek 密钥，或在本地 `.env` 中设置 `DEEPSEEK_API_KEY`。可用配置项见[环境变量模板](.env.example)。

| 操作 | 命令或配置 |
| --- | --- |
| 检查模型配置、iMessage 权限及后台服务 | `uv run alf doctor` |
| 打开 Mac 客户端 | `uv run alf app` |
| 启用登录后常驻 | 停止前台服务后执行 `uv run alf service install` |
| 离线运行 | `uv run alf --offline` 使用本地处理路径，不调用在线主模型与联网检索 |
| 配置主模型与判断模型 | 分别设置 `DEEPSEEK_MODEL` 和 `ALF_JUDGE_MODEL` |
| 建立本地语义索引 | `uv run alf index` 下载嵌入模型并为已有内容建立索引。全文检索可独立运行 |
| 导出混合记忆目录 | 核对数据目录和备份后执行 `uv run python scripts/migrate_memory.py`。[迁移脚本](scripts/migrate_memory.py)默认创建备份、导出文件并尝试建立 `memory` 软链接，已有迁移标记时跳过重新导出 |

### 数据隐私与备份

网页服务默认仅监听本机。启用云端模型后，选入请求的对话、记忆片段、任务材料和图片会发送给配置的服务商。密钥、数据库、记忆目录、附件、日志和备份应保留在本机。数据迁移需同时备份 SQLite 一致性快照与独立文件。数据库架构升级和混合记忆目录导出分别执行。

## 测试与诊断

在仓库根目录执行 `uv run pytest -q` 运行本地自动化测试。

| 验证范围 | 测试入口 |
| --- | --- |
| 工具选择、执行回执和失败处理 | [对话测试](tests/test_chat.py) · [注册表测试](tests/test_tool_registry.py) · 开发版 `tests/test_thin_actions.py` |
| 联网检索与来源校验 | [搜索测试](tests/test_websearch.py) |
| 事实归属与原话引用 | 开发版 `tests/test_memory_sources.py` |
| 图谱遍历与版本有效性 | [记忆连续性测试](tests/test_memory_continuity.py) · 开发版 `tests/test_memory_graph.py` |
| 检索与文件同步 | [检索测试](tests/test_retrieve.py) · [混合记忆测试](tests/test_hybrid_memory.py) |

在线评测会消耗 API 额度。`uv run python -m evals.judgement` 验证[模型判断](evals/judgement.py)，不执行业务操作。开发版 `uv run python -m evals.search --control-reps 3` 使用临时数据库验证联网检索、来源返回和故障处理。

[服务状态](http://127.0.0.1:8765/api/status)提供主模型与判断后端信息，[主动消息状态](http://127.0.0.1:8765/api/proactive)提供发送前核验模型信息。终端命令 `/usage` 显示调用用量。`model_calls` 按用途记录模型、耗时、用量及失败原因。评估用户可感知延迟时，应分别统计同步对话与异步整理的耗时。

[功能与授权说明](docs/features.md) · [需求与验收标准](SPEC.md)
