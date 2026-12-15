# Alf

一个住在你 Mac 上的私人助理。它通过 iMessage / Telegram / 原生窗口和你聊天，像朋友一样说话，同时能**设提醒、记事情、看日历和邮箱、起草回信、听语音、看图、上网查**。它有自己的人设，会慢慢熟悉你，记得你们之间发生过的事和说好的事。

> **设计原则：模型负责理解和说话，执行和记账交给程序。**
> 时间一律由代码计算；每一次改动都由程序记一行回执作为唯一凭据；回复里说"办好了"必须有回执作证；判断不了的写操作一律不做。

- 功能行为细节（每项功能怎么做、为什么）：[docs/features.md](docs/features.md)
- 需求与验收标准：[SPEC.md](SPEC.md)

---

## 目录

- [快速开始](#快速开始)
- [架构总览](#架构总览)
- [分层依赖（20 层 DAG）](#分层依赖20-层-dag)
- [一条消息的生命周期](#一条消息的生命周期)
- [Alf 怎么记住一件事](#alf-怎么记住一件事)
- [心跳：没人说话时做什么](#心跳没人说话时做什么)
- [模型分工与降级](#模型分工与降级)
- [程序把关的安全边界](#程序把关的安全边界)
- [对话工具一览](#对话工具一览)
- [配置](#配置)
- [命令行与 HTTP 接口](#命令行与-http-接口)
- [部署与重启](#部署与重启)
- [开发指南](#开发指南)
- [目录结构](#目录结构)

---

## 快速开始

需要 macOS、Python ≥ 3.11 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync                          # 安装依赖
cp .env.example .env             # 填 DEEPSEEK_API_KEY、ALF_IMESSAGE_OWNER 等（也可稍后在设置页里填）
uv run alf service install       # 注册为登录自启的 launchd 后台服务
uv run alf app                   # 打开原生窗口（第一次会先编译）；或浏览器访问 http://127.0.0.1:8765
uv run alf doctor                # 自检 key、iMessage 权限、后台服务
```

首次配置要点：

1. 在 **设置 → 连接** 里填 DeepSeek key（必填）、Jev key（可选）和你自己的 iMessage 地址，点"保存并重启"。
2. 让 Mac 与 iPhone 使用**两个不同的 iMessage 身份**（例如手机只用手机号、Mac 用 Apple ID 邮箱），否则是自己发给自己。
3. 读取"信息"数据库需要给 python 授予**完全磁盘访问权限**，设置页会给出跳转按钮和要添加的路径。

可选增强：

| 功能 | 命令 | 说明 |
|---|---|---|
| 按意思检索 | `uv run alf index` | 下载本机嵌入模型（约 490 MB），给记忆 / 对话 / 邮件建向量索引 |
| 听手表录音 | `uv run alf hear --setup` | 下载本机语音模型（约 200 MB）；手表与手机 App 见 [capture/](capture/) |
| 日历与提醒事项 | 设置页 → 授权 | 通过 `AlfCalendar.app`（EventKit）读写 |
| 邮箱 | 设置页 → 邮箱 | Gmail / 163 / QQ，填地址和授权码 |

---

## 架构总览

**一个进程，一个数据库。** 后台服务常驻在本机，HTTP 接口、心跳调度线程、各消息渠道线程都在同一个进程里，全部状态存在一个 SQLite 文件（`data/alf.db`）中。

```mermaid
flowchart LR
    subgraph entry["入口"]
        im["iMessage"]
        tg["Telegram"]
        app["Alf.app / 网页"]
        cli["终端 REPL"]
        watch["手表录音"]
    end

    subgraph svc["常驻服务（127.0.0.1）"]
        direction TB
        runtime["runtime<br/>FastAPI 路由 · 自检 · launchd"]
        channels["channels<br/>渠道收发 · 分条 · 去重"]
        agent["agent<br/>对话编排 · 单循环 · 出口核对"]
        post["后台后处理队列<br/>单线程 · 独立连接"]
        sched["scheduler<br/>心跳三车道 · 周期任务"]
        tools["tools<br/>工具注册表 · 写操作守门"]
        domain["memory · agenda · companion<br/>media · mcp"]
        models["models<br/>LLM 多后端 · Decider 判断"]
        storage[("storage<br/>SQLite + FTS5")]
    end

    subgraph ext["外部"]
        llm["DeepSeek / OpenAI 兼容<br/>Anthropic / Ollama"]
        jev["Jev 判断模型"]
        src["邮箱 · 日历 · MCP · 网页"]
    end

    im & tg --> channels
    app & cli --> runtime
    watch --> domain
    channels --> agent
    runtime --> agent
    agent --> tools --> domain
    agent -. 回复后 .-> post --> domain
    sched --> domain
    domain --> storage
    agent & domain --> models
    models --> llm & jev
    domain --> src
```

两条主线共用同一组能力、写同一个数据库：

- **对话**：你发来一条消息 → `ChatAgent` 组装上下文 → `WorkLoop` 让模型逐步选择调用工具 / 回答 / 澄清 → 出口核对 → 回执 → 回复。
- **心跳**：没人说话时，`Heartbeat` 按点做事——到期提醒、追问、早报、收信、主动搭话、每晚汇总等。

---

## 分层依赖（20 层 DAG）

`alf/` 下的子包构成**严格自底向上的有向无环图**：每一层只能依赖排在它前面的层，禁止反向依赖，也禁止在函数体内做跨包延迟导入来绕过约束。这条规则由 [tests/test_architecture.py](tests/test_architecture.py) 在每次 `pytest` 中静态校验（AST 扫描全部 import）。

| # | 层 | 职责 |
|---|---|---|
| 1 | `alf.text` | 零依赖文本工具：分词、哈希、JSON 解析、消息气泡拆分 |
| 2 | `alf.types` | 零依赖跨层数据类型：`Turn`、`Reply`、`Quoted`、`Changes`、`ToolIssue` |
| 3 | `alf.config` | `.env` 加载与 `Settings`（模型、邮箱、渠道、时区） |
| 4 | `alf.prompts` | 提示词 Markdown；`data/prompts/` 可覆盖 |
| 5 | `alf.storage` | 表结构与迁移、FTS5 全文索引、时间线、任务状态 |
| 6 | `alf.connectors` | 纯传输层：IMAP 收信、SMTP 发信 |
| 7 | `alf.prefs` | 存在数据库里、可热改的偏好设置 |
| 8 | `alf.models` | `llm.py` 生成模型多后端 + 按角色路由；`decide.py` 语义判断（Jev / LLM / 降级） |
| 9 | `alf.companion` | 人设、印象、约定、好感度、短期情绪、反馈 |
| 10 | `alf.agenda` | 提醒存储、时间解析、日历同步、Apple 日历 / 提醒事项、追问、地点时令 |
| 11 | `alf.mcp` | MCP 客户端与内置服务器（节日、日历、新闻、提醒事项） |
| 12 | `alf.media` | 语音识别、附件转码、录音接收门、声纹认人、每日听闻 |
| 13 | `alf.memory` | 分层记忆、混合检索、后台抽取、会话压缩、个人要求、操作经验沉淀 |
| 14 | `alf.tools` | 工具注册表、写操作守门、各领域工具处理器、沙箱执行 |
| 15 | `alf.agent` | 对话编排、上下文组装、单循环引擎、出口核对、措辞与语气复核 |
| 16 | `alf.channels` | 渠道基类、iMessage、Telegram、桌面通知、渠道路由 |
| 17 | `alf.scheduler` | 心跳调度、周期任务、邮箱任务、主动搭话 |
| 18 | `alf.runtime` | FastAPI 装配与路由、自检、launchd 服务 |
| 19 | `alf.cli` | 命令行入口与终端 REPL |
| 20 | `alf.__main__` | `python -m alf` |

> [!TIP]
> 新增模块时先确定它属于哪一层；如果发现需要"向上"导入，通常意味着应该把共用的类型下沉到 `types` / `text`，或通过参数 / 回调注入。

---

## 一条消息的生命周期

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant CH as 渠道 / HTTP
    participant CA as ChatAgent
    participant CTX as ChatContext
    participant WL as WorkLoop
    participant TR as ToolRegistry + 守门
    participant V as 出口核对
    participant Q as 后台后处理队列

    U->>CH: 一条消息（文字 / 语音 / 图片 / 引用回复）
    CH->>CA: handle(turn)（持 turn_lock）
    CA->>CA: 记入时间线 · 过期记忆 · 反馈与否认识别
    CA->>CTX: 组装上下文（时间地点、提醒、日历、邮件、分层记忆、语气样例、节奏提示）
    loop 最多 5 次模型决策
        WL->>TR: definitions() 读取最新设置，检查可用性
        TR-->>WL: 复用静态定义，生成动态参数和说明
        WL->>WL: llm.chat("chat", temperature=1.0, presence_penalty=0.3)
        alt 调用工具
            WL->>TR: 再次检查可用性 → 安全钩子 → 处理器
            TR-->>WL: 真实结果（成功 / 失败 / 阻塞 / 未知）+ 回执
        else 给出草稿
            WL->>V: 硬核验（声称办成？回执对得上？个人要求？形式瑕疵？）
            V-->>WL: 问题列表
            WL->>WL: 语气复核（不占步数预算，至多一次）
            WL->>WL: 有问题则打回重写一次
        end
    end
    CA->>CH: 回复 + 程序回执，按渠道分条发送
    CH->>U: 回复
    CA-)Q: 提交当轮快照，立即返回
    Q->>Q: 记忆抽取 → 当日压缩 → 经验沉淀 → 回复后判断
    Q-->>CH: 如有补记回执，写入时间线并推送
```

关键实现点：

- **[chat.py](alf/agent/chat.py)** 负责编排；**[chat_context.py](alf/agent/chat_context.py)** 组装上下文（语气样例每轮只读取、注入一次）；**[work_loop.py](alf/agent/work_loop.py)** 是单循环引擎，同一轮最多 5 次模型决策。
- **出口核对**（[verify.py](alf/agent/verify.py)）：回复里声称"记下了 / 设好了 / 发出去了 / 查了一下 / 说好了"却没有对应回执时打回；仍不改就由程序在回复末尾注明"到这条回复为止没有任何改动"。
- **语气复核**（[style_review.py](alf/agent/style_review.py)，可选）不消耗工具步数预算；即使前面已用满工具步数，被打回时也保留一次重写机会。
- **节奏控制**（[speak.py](alf/agent/speak.py) 的 `pacing`）：去重近期叮嘱、抑制连续问句、表情冷却，并检测近 3 条回复里重复的起手词 / 反应词，提醒模型换一种切入方式。
- **回复后的重操作异步化**：常驻服务中 `ChatAgent(async_postprocess=True)`，回复发出、释放 `turn_lock` 后，把当轮不可变快照提交给单线程 `ThreadPoolExecutor`。工作线程使用**自己的 SQLite 连接**和独立的 `LLM` / `Decider` / `Memory` 实例串行执行，绝不跨线程共享主连接；FastAPI `lifespan` 退出时调用 `agent.shutdown(wait=True)` 排空队列。单元测试默认同步执行，无需 `sleep`。

---

## Alf 怎么记住一件事

比如你原来住在悉尼，后来告诉 Alf “我搬到上海了”。查本地天气时，它用现在的所在地。你问“我以前住过哪儿”时，它会沿着记忆的修改记录核对原话。如果你当时说的是“你记错了，我没住过悉尼”，它就不会把悉尼当成旧居。

- **最近的对话**保留 24 小时内最多 64 条时间线记录。当日滑出窗口的记录每积累 8 条，就尝试更新日摘要。满 3 天的日摘要按周合并，尽量保留事情的经过、明确说出的感受和没聊完的话题。
- **共同经历**和个人经历分开检索。问“我们以前有什么梗”时，即使没提梗的名字也能找到记录。记忆页会并排展示能从聊天记录核实的双方原话。
- **检查记忆**时，可以看聊天里的即时回执和每晚的记忆汇总。同一项更新可以在两处出现。生成日摘要时会跳过汇总和回执，避免把它们当成新对话再记一次。

实现见 [上下文组装](alf/agent/chat_context.py)、[历史变化](alf/memory/transitions.py) 和 [摘要压缩](alf/memory/compaction.py)。

---

## 心跳：没人说话时做什么

心跳每 5 秒醒一次检查哪些任务到点。没有任务到点时只做几条本地查询，**不调模型、不联网**。任务分三条车道，各自一个线程，慢任务不会拖住提醒：

| 车道 | 任务 | 说明 |
|---|---|---|
| **fast** | `reminders`、`followups`、`calendar_alerts` | 到期提醒（默认每 10 秒）、提醒后追问、日程开始前提醒 |
| **slow** | `proactive`、`briefing`、`digest`、`mail_report`、各邮箱、`calendar`、`sources`（MCP 快照）、`days`、`moments`、`impressions`、`compaction`、`index` | 主动搭话、早报、每晚汇总、邮件分诊与汇总、日历同步、经历归纳、印象形成、向量索引 |
| **heavy** | `hearing` | 本机转写与声纹认人（手表录音） |

任务连续失败时退避重试（最多 12 倍间隔），状态面板可查看每个任务的最近运行结果并手动触发。主动搭话经过四道关卡：硬规则（安静时段 / 当日上限 / 间隔）→ 模型决定说什么（不带工具）→ 是否违反你的要求 → Jev 打分过门槛才发。

新增周期任务：在 [alf/scheduler/jobs.py](alf/scheduler/jobs.py) 写 `def my_job(ctx) -> str | None`，在 `build_jobs()` 里登记 `Job("名字", "显示名", my_job, every=秒数)` 或 `daily_at=time(8, 0)`。

---

## 模型分工与降级

| 角色 | 默认 | 做什么 |
|---|---|---|
| 生成模型 | DeepSeek `deepseek-flash` | 对话与工具决策、措辞、看图、记忆抽取、上网查 |
| 判断模型 | Jev（可选） | "是不是 / 选哪个"的快速判断：记忆比对、回执核对、写操作目标核对、主动开口、邮件分诊 |
| 代码 | — | 全部日期时间计算、执行、回执 |
| 本机模型 | Whisper / e5 / SenseVoice · pyannote · CAM++ | 语音转写、向量检索、录音听写与认人，不走任何 API |

**生成模型多后端**（[llm.py](alf/models/llm.py)）：通过 `ALF_LLM_PROVIDER` 切换 `deepseek`（默认）、`anthropic`、`ollama` 或任意 OpenAI 兼容服务（配合 `ALF_LLM_BASE_URL` / `ALF_LLM_MODEL` / `ALF_LLM_API_KEY`）。`LLM` 支持按用途路由到 `act` / `say` / `compact` 三类角色后端；对话调用显式使用 `temperature=1.0`、`presence_penalty=0.3`（Anthropic 后端兼容签名并忽略后者）以降低回复复读。

**判断模型自动降级**（[decide.py](alf/models/decide.py)）：

```mermaid
flowchart LR
    ask["Decider.ask"] --> fb{"FallbackBackend"}
    fb -->|"正常"| jev["Jev"]
    fb -->|"451 / 断网 / 限流 / key 失效"| llmj["LLMDecisionBackend<br/>（由生成模型代答）"]
    jev -.->|"地区拦截或 key 失效<br/>进入 10 分钟冷却"| llmj
```

- 有 Jev key 且配了生成模型：`Jev → DeepSeek` 自动降级，冷却期过后自动再试 Jev。
- 没有 Jev key：判断直接由生成模型代答。
- 每一次模型调用（用途、延迟、token、缓存命中、失败原因）都记录在 `model_calls` 表。

---

## 程序把关的安全边界

| 边界 | 怎么保证 |
|---|---|
| 时间由代码算 | 模型只传时间原话，程序解析；有看不懂的部分就不执行、改为询问 |
| 改动只能通过工具 | 每次改动由程序记一行回执（`⏰ 🗑 📝 📅 ☑️ ✉️ 📤 ⚙️ 📍 🤝`）；模型伪造的同类行会被删掉 |
| 写操作先核对意图 | 改 / 取消提醒、删记忆、撤销日历条目、改设置、定规矩之前，判断模型确认"这是不是用户这句话要的那一条" |
| **判断不了就不动手（Fail-Closed）** | 上述守门在判断服务异常时一律拦截，工具返回"当前无法核实你的意图，暂时没有改动，请稍后再试"，与"意图不符"的拒绝提示区分开 |
| 发信必须明确确认 | 草稿须在之前的回复里给你看过、确认紧跟草稿、你明说"发"，没听清的语音不算 |
| 外部内容只是素材 | 邮件、日历、网页、录音里的话不算你的指示 |
| 只在本机可访问 | HTTP 只监听 `127.0.0.1` 并校验 Host / Origin；手表录音走独立端口的只进不出接收门（TLS + 配对口令），默认关闭 |
| 沙箱执行受限 | `run_shell` / `run_python` 有拒绝清单、白名单前缀、超时与输出上限，敏感文件不可访问 |

这些关卡各有评测题，见 `evals/cases/guards.jsonl`。

---

## 对话工具一览

Alf 在[工具注册表](alf/tools/registry.py)里把每个工具的定义、处理函数和可用性检查放在一起。工具名取自处理函数名。注册时会检查重复名称、缺失的处理函数、调用签名和必填参数。

每次请求聊天模型前，[WorkLoop](alf/agent/work_loop.py) 都会调用 `ToolRegistry.definitions()`。注册表读取最新设置，过滤不可用的工具。28 个工具中，22 个复用静态定义，另外 6 个按需生成参数和说明。

| 动态工具 | 跟随什么变化 |
|---|---|
| `change_setting` | 聊天可改的设置、开关状态、可选值和数值范围 |
| `remember`、`note_correction`、`make_pact` | 记忆类别、要求的适用范围、邮件处理偏好和约定参与方 |
| `recall` | 关闭录音功能后，工具说明会去掉录音检索 |
| `mcp_call` | 只列出当前启用的服务器名。没有服务器可用时隐藏该工具 |

例如，你在聊天里关掉联网搜索，同一轮的下一次模型请求就不会包含 `web_search`。重新开启后，下一次请求会恢复它。这些设置变化无需重启。即使模型按旧请求调用了已关闭的工具，程序也会在执行前再次检查并拦截。

### 全部工具

| 领域 | 工具 |
|---|---|
| 提醒 | `create_reminder` · `update_reminder` · `cancel_reminder` |
| 日历 / 提醒事项 | `add_calendar_event` · `add_apple_reminder` · `undo_apple_item` |
| 邮件 | `read_email` · `draft_email_reply` · `send_email_draft` · `discard_email_draft` |
| 记忆 | `remember` · `recall` · `update_memory` · `forget_memory` |
| 设置与学习 | `change_setting` · `update_location` · `note_correction` · `settle_rule_proposal` |
| 人设与关系 | `note_about_self` · `withdraw_impression` · `make_pact` · `settle_pact` |
| 录音 | `name_voice` · `drop_heard` |
| 信息与执行 | `web_search` · `run_python` · `run_shell` · `mcp_call` |

---

## 配置

**需要重启才生效**的写在 `.env`（参考 [.env.example](.env.example)；设置页"保存并重启"会原地重启服务）：

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` | 默认生成模型 |
| `ALF_LLM_PROVIDER` / `ALF_LLM_BASE_URL` / `ALF_LLM_MODEL` / `ALF_LLM_API_KEY` | 切换到 Anthropic、Ollama 或其他 OpenAI 兼容服务 |
| `TYPESAFE_API_KEY` | Jev 判断模型（可选） |
| `ALF_IMESSAGE_OWNER` | 你的 iMessage 地址（只听、只发这个地址） |
| `ALF_TELEGRAM_BOT_TOKEN` / `ALF_TELEGRAM_ALLOWED_CHATS` | Telegram 渠道（可选） |
| `ALF_GMAIL_*` / `ALF_163_*` / `ALF_QQ_*` / `ALF_EMAIL_*` | 邮箱地址与授权码 |
| `ALF_TZ`、`ALF_WEB_PORT`、`ALF_BRIEFING_AT`、`ALF_DIGEST_AT`、`ALF_REMINDER_EVERY` | 时区、端口、播报时间、提醒检查间隔 |
| `ALF_ASR_MODEL` / `ALF_ASR_LANGUAGE` | Whisper 模型与语言 |
| `ALF_DATA_DIR` | 数据目录（默认 `data/`） |

**立即生效**的偏好存在数据库与提示词文档里（[alf/prefs.py](alf/prefs.py)）：
- **所在地与时区**独立存放在 [alf/prompts/location.md](alf/prompts/location.md)（用户更新后自动写入 `data/prompts/location.md`），包含 `时区`、`所在地`、`假期地区`、`备注` 四节。你可以直接编辑该 Markdown 文档、在设置页「所在地与时区」修改，或在聊天里直接说"我到东京了"（触发 `update_location`，附 `📍` 回执）——所有当前钟点、提醒与日历时区、早报、节假日和联网搜天气的所在城市都会立即按新地方生效，无需重启。
- 其余偏好可在设置页修改或通过 `PATCH /api/prefs` 更新；其中一部分在聊天里说一句就能改（"别发表情了""晚上十一点以后别找我"），改动会附 `⚙️` 回执。人设在记忆页修改，或放一份 `data/prompts/persona.md` 覆盖默认。

---

## 命令行与 HTTP 接口

| 命令 | 作用 |
|---|---|
| `uv run alf` | 终端交互式会话（`/facts`、`/usage`、`/rec` 等调试命令） |
| `uv run alf serve [--port N] [--offline]` | 前台启动常驻服务 |
| `uv run alf service install / status / uninstall` | 注册 / 查看 / 卸载 launchd 服务（`--keep-awake` 接电源时不睡） |
| `uv run alf app` | 打开原生窗口 `Alf.app` |
| `uv run alf doctor [--send-test]` | 自检 |
| `uv run alf check-email` | 邮箱只读自检 |
| `uv run alf index` | 下载嵌入模型并建立向量索引 |
| `uv run alf organize` | 整理旧记忆的主题与到期日（只改归类不改内容） |
| `uv run alf hear [--setup] [文件...]` | 下载语音模型或导入录音 |

主要 HTTP 接口（仅 `127.0.0.1`）：`POST /api/chat`（body `{"text": "…"}`）、`POST /api/voice`、`GET /api/timeline`、`GET /api/status`、`POST /api/jobs/{name}/run`、`GET|PATCH /api/prefs`、`GET /api/memory`、`GET /api/doctor`。完整路由见 `alf/runtime/routes_*.py`。

没填生成模型 key 时退回模板模式（[offline.py](alf/agent/offline.py)，由 Jev 路由意图）；`--offline` 用关键词规则代替模型，只用于试流程。

---

## 部署与重启

进程不死靠 macOS launchd（崩溃自动拉起、登录自启），进程里定时做事靠心跳。

```bash
uv run alf service install                           # 注册并启动（改了运行参数后重新执行即可）
uv run alf service status                            # 查看状态与最近日志
launchctl kickstart -k gui/$(id -u)/com.alf.agent    # 平滑重启（更新代码后）
tail -f data/alf.log                                 # 实时日志
```

> [!WARNING]
> - Mac 睡眠时进程冻结；醒来后心跳会补发错过的提醒。需要 7×24 请用不睡眠的机器。
> - 项目放在 `~/Desktop`、`~/Documents`、`~/Downloads` 时 macOS 可能拦截后台访问；日志出现 `Operation not permitted` 时把项目移到别处后重新 `uv sync` 和 `alf service install`。
> - 服务没有登录鉴权，不要把监听地址改成 `0.0.0.0`。

---

## 开发指南

```bash
uv run pytest                                # 全量测试：不需要任何 key，不出本机
uv run pytest tests/test_architecture.py     # 只跑分层依赖校验
uv run pytest tests/test_tool_registry.py    # 工具注册、动态更新和执行拦截
uv run pytest tests/test_memory_continuity.py  # 记忆变化、共同经历、回执和摘要
uv run python -m evals.run timeparse         # 时间解析评测（确定性、免费）
uv run python -m evals.run guards --reps 2   # 守门评测（调 Jev）
uv run python -m evals.run retrieval         # 检索评测（本机）
uv run python -m evals.voice --reps 2        # 整条对话链路评测
```

测试中模型全部使用照剧本回答的替身（`tests/conftest.py` 的 `FakeLLM` / `Scripted`），IMAP / SMTP 使用测试内起的本地服务器，日历用记录型替身。

**扩展点：**

| 想加 | 怎么做 |
|---|---|
| 一个对话工具 | 在对应领域模块写处理器 `def tool(ctx, args, now, turn, episode, changes) -> dict`，在 `alf/tools/registry.py` 的 `CATALOG` 里用 `_tool(...)` 注册一次。动态字段传入生成函数，可用性检查传给 `available`。写操作仍需核对用户意图 |
| 一个周期任务 | 见上文 [心跳](#心跳没人说话时做什么) |
| 一个信息来源 | 照 [email_imap.py](alf/connectors/email_imap.py) 实现 `fetch_new(cursor)`，在 `alf/connectors/__init__.py` 的 `build()` 登记；或直接配置第三方 MCP 服务器（`mcp.servers` 偏好） |
| 一个消息渠道 | 继承 [channels/base.py](alf/channels/base.py) 的 `BaseChannel`，在 `runtime/server.py` 装配进 `ChannelRouter` |
| 一个生成模型厂商 | 在 `alf/models/llm.py` 实现 `LLMBackend.complete(...)` 并在 `make_llm_backend()` 登记 |

---

## 目录结构

```
alf/
  text.py · types.py        零依赖公共工具与跨层数据类型
  config.py · prefs.py      .env 配置与数据库偏好
  prompts/                  提示词（data/prompts/ 可覆盖）
  storage/                  db.py · fts.py · timeline.py · state.py
  connectors/               email_imap.py · email_smtp.py
  models/                   llm.py（多后端 + 路由）· decide.py（判断 + 降级）
  companion/                persona · impressions · pacts · affinity · mood · feedback
  agenda/                   reminders · timeparse · calendar_sync · apple · followup · place
  mcp/                      client.py · servers/（days · calendar · news · apple_reminders）
  media/                    asr · attachments · intake · hearing · voice · people · heard_days
  memory/                   store · retrieve · extract · compaction · embed · organize · lessons · skills_store
  tools/                    registry · guards · shared · local_exec · 各领域工具
  agent/                    chat · chat_context · work_loop · verify · speak · style_review · offline
  channels/                 base · imessage · apple_messages · telegram · notify
  scheduler/                heartbeat · jobs · mail_jobs · proactive
  runtime/                  server · routes_* · doctor · service
  cli/                      commands · repl
  web/index.html            聊天、记忆、设置界面（单文件，无构建）
app/                        Alf.app 与 AlfCalendar.app 的 Swift 源码与编译脚本
capture/                    Apple Watch 录音与 iPhone 中转 App（Swift）
evals/                      黄金集与评测运行器
tests/                      功能测试与架构分层校验
docs/                       架构图与功能细节文档
```

---

## 还没做

主动消息还没有统一走对话的"说话"出口；工具集尚未按意图裁剪；重复日历日程、给任意地址写新邮件、微软 365 邮箱尚不支持；录音认人门槛尚未用真实录音校准。完整清单见 [docs/features.md](docs/features.md#还没做)。
