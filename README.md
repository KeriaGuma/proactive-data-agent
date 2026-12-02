# ChatBI Agent: Proactive Data Agent with Business Ontology & Verifiable SQL Guardrails

面向企业级数据分析场景的 **两级主动型数据 Agent（Two-Stage Proactive Sentinel + Lightweight Business Ontology）** 与 **可验证问数 / 自主二阶归因引擎**。

本项目围绕 AI Agent 应用工程落地的六个核心命题构建，并在物理隔离的防泄漏评测框架下完成 **内域 Olist 612 例消融实验（含首次解封保留集）** 与 **外部 Spider 2.0-Lite 398 表检索 + Local SQLite 全量 135/135 端到端评测**：

1. **对标标杆级 Data Agent 的两级主动看护 + 常驻数字员工协同（v0.4 Proactive Sentinel & Feishu Bot）**
   - **动态水位与局部暗雷主动发现**（[`src/chatbi/proactive/watermark.py`](src/chatbi/proactive/watermark.py)）：支持动态锚定数仓最新完整分区水位（`rolling_mom` / `rolling_7d_wow` / `mtd_vs_prev`）、历史序列自适应 **Z-Score 基线**，以及大盘平稳时的 **子空间暗雷扫描（Subspace Spotlight，识别被正负抵消掩盖的区域/类目骤降）**；
   - **L1 零成本分诊 $\rightarrow$ L2 结构化与非结构化融合深度研究**（[`src/chatbi/proactive/deep_research.py`](src/chatbi/proactive/deep_research.py)）：先过观测天数门控与四层业务本体事件日历降噪，命中重点异动后可一键升级 **Plan + ReAct 深度研究**——横向联立核查订单、客单、物流准时率、评价均分与取消率，对低分评价做**服务端隐私脱敏语义槽点聚合**，并融合经营规则知识库生成可执行行动建议；
   - **常驻订阅式《智能经营洞察报告》与飞书双向机器人**（[`src/chatbi/proactive/briefing.py`](src/chatbi/proactive/briefing.py) / [`src/chatbi/notifications/feishu_bot.py`](src/chatbi/notifications/feishu_bot.py)）：支持按租户权限生成北极星指标经营简报并切换 **「仅管理层结论（Executive）」vs「含 AI 推理轨迹与 AST RLS SQL（Full Trace）」** 双粒度分享；支持飞书交互卡片按钮原地回调、沿告警线程（Thread）继承 RLS 追问、本地零公网 WebSocket 长连接及网页内置飞书交互仿真沙箱。
2. **自适应双速编排（`AdaptiveOrchestrator`：固定流程 vs 自主循环的准确率-成本边界）**
   - 手写单步可控 Agent Harness（保留五节点固定工作流 `WorkflowRuntime` 等价对照），协同 **确定性指标/跨期编译（Fast Path）** 与 **可证伪假设驱动的二阶正交归因循环（`InvestigationRuntime`）**，通过实时 `prompt_tokens` 收尾预留机制防止上下文膨胀超时。
3. **双路混合检索与外键图闭包（Hybrid RAG + FK Graph Closure）**
   - 采用 **中英混合分词 Okapi BM25 + 向量检索（支持 OpenAI 兼容 `/embeddings` 稠密向量接口及无领域硬编码的子词 N-Gram 离线兜底）+ RRF（倒数秩融合）**，结合 **声明式外键最短路径闭包（`expand_fk_closure`）** 自动补全桥接主表，表集合完整召回率从纯 BM25 的 `50.0%` 提升至 `75.0%+`，并在单轮问数上降低 **26.7%~33.1% Token 消耗**。
4. **防幻觉 `sqlglot` AST 静态护栏与零拷贝行列权限隔离**
   - 执行前静态拦截 **跨 CTE/子查询的 1:N 多事实表连接乘法放大（Chasm Trap，区分 `DISTINCT` 与 `DISTINCT ON(parent_key)` 粒度）**、必选有效订单状态过滤缺失与 Top-N 截断二次重排；
   - 基于 AST 重写实现单库零拷贝 **多租户行级隔离（RLS，阻断同名 CTE 遮蔽攻击）** 与 **敏感 PII 列拦截（Column RBAC，阻断 `SELECT *`、DuckDB 整行结构体别名投影与动态 `COLUMNS()` 通配）**；API 层内置 `scrypt` 认证、HMAC 会话令牌、全站 CSP 头与防跨租户投毒的 Badcase Few-shot 审核门控。
5. **可执行分析技能沉淀（Executable Skills / SOP）**
   - 支持将验证通过的问数或二阶归因会话一键抽取为参数化蓝图，后续切换时间窗时 **0 次模型调用** 确定性重放，并实时套用当前调用者的 AST 行/列权限。
6. **v0.5 生产级工程化、MCP 生态标准与任务级多模型路由**
   - **可靠性与可观测性**（[`src/chatbi/observability.py`](src/chatbi/observability.py) / [`src/chatbi/engine/storage.py`](src/chatbi/engine/storage.py)）：SQLite WAL 每步持久化 Checkpoint（支持 `POST /api/v1/chat/resume` 崩溃/取消后无损断点续传）、查询类工具幂等、SSE 断连主动取消上游推理、OpenTelemetry 兼容 Span 追踪与 Prometheus `GET /api/v1/metrics`；
   - **标准 MCP Server（Drop-in 查数防火墙）& 跨模型分层路由**（[`src/chatbi/mcp_server.py`](src/chatbi/mcp_server.py) / [`src/chatbi/model_router.py`](src/chatbi/model_router.py) / [`src/chatbi/orchestration/router.py`](src/chatbi/orchestration/router.py)）：提供 JSON-RPC 2.0 MCP 服务（`POST /api/v1/mcp` + stdio），支持独立 `validate_sql` 干跑预检与 `execute_readonly_sql`（内置 `observe / standard / strict` 三档语义护栏灰度、作用域/行号级定位与改写建议、且 RLS/RBAC 安全红线永不降级），外部 Agent（Claude Desktop / Cursor / LangGraph）可一行配置复用校验层而不接管其 Prompt；基于 `ModelCapabilityCatalog` + Pydantic 判别联合校验实现阿里云百炼/DeepSeek 多模型接入，并支持 Layer-1 结构规则 + Layer-2 `qwen-flash` 1–5 级语义评分（`CHATBI_ROUTER_THRESHOLD`）+ Layer-3 整轮干净重跑兜底；
   - **零 Token OOD 拒答、生产级分层检索与 Spider 2.0-Lite 外部全量验证**（[`src/chatbi/context/hybrid_rag.py`](src/chatbi/context/hybrid_rag.py) / [`src/chatbi/guardrails/sanity.py`](src/chatbi/guardrails/sanity.py) / [`src/chatbi/ontology/bootstrapper.py`](src/chatbi/ontology/bootstrapper.py)）：前置 `QuerySlotProfile` 识别域外无数据指标并 0-Token 拒答；构建 **L0 RBAC 权限前置过滤（防外键越权桥接）+ L1 层级域路由 + L2 宽粗排/`gte-rerank-v2` 精排/动态分数截断 + L3 RSI 隐式外键闭包与宽表列剪枝 + L4 `inspect_schema(table=...)` 动态补表**，在 **Spider 2.0-Lite 30 库 432 张真实表**上将 27k DDL 压缩至 **`872` Token（−96.8%）**的同时把全表集召回推升至 **`95.8%`（单表 `98.7%`，`top_k=20` 达 `100%`）**；并在 **Local SQLite 完整 135/135 题（Pass@1 零泄漏）** 达到 **`90/135 (66.7%)` Official EX / `78/135 (57.8%)` Strict EX**（思考模式配对增益 **+9.7 pp**, $p=0.0072$，成本仅 +3.9%）。

---

## 系统架构概览

```mermaid
flowchart TD
    subgraph Proactive["L1 常驻主动看护层 (0 LLM Token)"]
        Cron["ProactiveScheduler"] --> Gate["数据完整性门控 & 去重"]
        Gate --> Cal["四层业务本体 · 事件日历降噪"]
        Cal -->|真异常| OntRCA["两因素对称分解 + 一/二阶正交下钻"]
        OntRCA --> Feishu["飞书交互卡片 (HMAC-SHA256) / 反馈回流本体"]
    end

    subgraph Interactive["L2 交互式双速编排层 (Workbench SSE)"]
        User["用户提问 / 飞书卡片深链"] --> Auth["scrypt 鉴权 · HMAC 会话 · 租户 Scope"]
        Auth --> Router["AdaptiveOrchestrator 双速路由"]
        Router -->|单期/两期确定性问数| Fast["Fast Path: 歧义门控 + 语义编译 / 受控 ReAct"]
        Router -->|复杂异动归因| Deep["Deep Path: InvestigationRuntime 假设注册与二阶下钻"]
        RAG["Hybrid RAG (BM25 + Embedding + RRF + 外键图闭包)"] --> Fast
        RAG --> Deep
    end

    subgraph Engine["可验证执行与 AST 安全护栏层"]
        Fast & Deep & OntRCA --> Guard["sqlglot AST 护栏: 1:N 扇出拦截 · 状态校验 · 交付契约"]
        Guard --> RLS["零拷贝 AST 行级隔离 (RLS) + Column RBAC + 明细 LIMIT"]
        RLS --> DB[("DuckDB / PostgreSQL 只读数仓 + SQLite WAL Artifact 库")]
    end
```

---

## 核心评测结果摘要（Model: `deepseek-flash`）

> 严格遵守防泄漏评测规范：`src/chatbi` 与 `src/chatbi_eval` 物理隔离（由 [`tests/test_architecture_isolation.py`](tests/test_architecture_isolation.py) 强制校验）；开发迭代仅在 `dev` 进行，代码冻结后一次性解封保留集 `test.jsonl`（30 题）与 `holdout.jsonl`（16 题）。

### Exp-1：问数与歧义澄清基准（`dev` 48 题 + 封存保留集 `test` 30 题）

*注：冻结主实验在离线无外部 Embedding Key 环境下使用确定性特征哈希通道与 BM25 RRF 融合；生产/在线环境支持配置 `CHATBI_EMBEDDING_MODEL` 接入稠密向量服务。*

| 数据集与版本 | 对照组 | 端到端准确率 | 平均 Token / 题 | 预算耗尽数 | 清晰题误反问 | 相对基线统计检验 / 权衡说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`test` 保留集 · 清晰版** (30 题) | `raw_react_text` (全量上下文自由SQL) | 30/30 (100.0%) | 27,610 | 0 | 0 | 全量塞入 19 条参考 SQL 基线 |
| **`test` 保留集 · 清晰版** (30 题) | `fixed_workflow` (五节点固定流程) | 26/30 (86.7%) | 15,462 | 0 | 1 | −13.33 pp ($p=0.125$) |
| **`test` 保留集 · 清晰版** (30 题) | **`adaptive_agent_hybrid` (冻结主方案)** | **28/30 (93.3%)** | **18,473 (−33.1%)** | **0** | **0** | −6.67 pp ($p=0.50$，无显著差异，省 1/3 Token) |
| **`dev` 开发集 · 清晰版** (48 题) | **`adaptive_agent_cached_planned` (静态前缀缓存)** | **48/48 (100.0%)** | **4,725 等效计费** (命中率 **94.4%**) | **0** | **0** | 较 `hybrid` **+12.50 pp** ($p=0.031$)，未缓存输入仅 1,525 |
| **`dev` 开发集 · 歧义版** (48 题) | `raw_react_text` | 5/48 (10.4%) | 56,721 | 28 | — | 基线（缺失口径反复试错超时） |
| **`dev` 开发集 · 歧义版** (48 题) | `fixed_workflow` | 3/48 (6.3%) | 26,074 | 0 | — | −4.17 pp ($p=0.688$) |
| **`dev` 开发集 · 歧义版** (48 题) | **`adaptive_agent_hybrid` (含歧义门控)** | **15/48 (31.3%)** | **40,417 (−28.7%)** | **14** | — | **+20.83 pp ($p=0.00195$，显著提升)** |
| **`dev` 开发集 · 歧义版** (48 题) | **`adaptive_agent_cached_planned` (静态前缀缓存)** | **14/48** (含支撑列精确 **18/48, 37.5%**) | **16,916 等效计费** (命中率 **96.0%**) | **11** | — | **+18.75 pp** ($p=0.012$)，等效成本再降 **58.1%** |
| **`test` 保留集 · 歧义版** (30 题) | `raw_react_text` | 6/30 (20.0%) | 57,588 | 18 | — | 基线 |
| **`test` 保留集 · 歧义版** (30 题) | `fixed_workflow` | 0/30 (0.0%) | 25,390 | 0 | — | −20.00 pp ($p=0.031$) |
| **`test` 保留集 · 歧义版** (30 题) | **`adaptive_agent_hybrid` (含歧义门控)** | **11/30 (36.7%)** | **40,192 (−30.2%)** | **8** | — | **+16.67 pp** (95% CI `[0.0, +36.67]`) |

### Exp-2（D6）：经营异动归因三组消融与 Oracle 根因命中率（`dev` 32 题 + `holdout` 16 题）

针对核心工程问题——*“固定流程已经能算准一维报表，为什么异动归因必须引入自主 Agent？”*——同时考核 **数值无幻觉核验率（Faithfulness）** 与 **DuckDB Oracle 一阶/二阶交叉根因召回率（Root-Cause Hit@1）**：

| 数据切分 | 调查策略组 | 数值与权限核验率 | 异动题均查库数 | 一阶主因召回 (1st-Order Hit) | 非稀疏二阶交叉根因召回 (2nd-Order Hit) | 可证伪假设检验覆盖 | 平均 Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev` 32 题** (19 异动 / 15 非稀疏) | `query_summarize` (仅查总数) | 32/32 (100%) | 3.79 | 0 / 19 (0.0%) | 0 / 15 (0.0%) | 0 / 19 | 700 |
| **`dev` 32 题** (19 异动 / 15 非稀疏) | `fixed_drilldown` (固定全维平铺) | 32/32 (100%) | 6.79 | 19 / 19 (100%) | 0 / 15 (0.0%) | 0 / 19 | 1,515 |
| **`dev` 32 题** (19 异动 / 15 非稀疏) | **`autonomous` (假设驱动自主下钻)** | **32/32 (100%)** | **6.63** | **19 / 19 (100%)** | **13 / 15 (86.7%)** | **19 / 19 (100%)** | **22,961** |
| **`holdout` 16 题** (10 异动 / 8 非稀疏) | `query_summarize` (仅查总数) | 16/16 (100%) | 3.60 | 0 / 10 (0.0%) | 0 / 8 (0.0%) | 0 / 10 | 725 |
| **`holdout` 16 题** (10 异动 / 8 非稀疏) | `fixed_drilldown` (固定全维平铺) | 16/16 (100%) | 6.60 | 10 / 10 (100%) | 0 / 8 (0.0%) | 0 / 10 | 1,503 |
| **`holdout` 16 题** (10 异动 / 8 非稀疏) | **`autonomous` (假设驱动自主下钻)** | **16/16 (100%)** | **6.10** | **10 / 10 (100%)** | **5 / 8 (62.5%)** | **10 / 10 (100%)** | **23,195** |

### Exp-3：外部百表级基准 Spider 2.0-Lite（398 表检索 & Local SQLite 全量 135/135）与跨模型分层实测

为验证系统在“数百张真实表 + 无治理脏库 + 跨模型切换”下的真实泛化能力，接入公开工业基准 **Spider 2.0-Lite**（对齐官方 328 个多等价答案 CSV，零人工口径泄漏）与阿里云百炼多模型配对评测：

| 评测任务与配置 | 核心指标（Official / Recall） | 严格指标 / 对比增益 | 效率与成本 |
| :--- | :---: | :---: | :--- |
| **Spider 2.0-Lite 432 表生产级分层检索** (`dom=3` + `gte-rerank-v2` + 动态截断 + 宽表剪枝) | 表召回 **`98.7%`**（`top_k=20` 达 `100%`） | 全表集召回 **`95.8% (23/24)`**（**+29.1 pp**，零召回损省 20.7% Token） | 27,255 → **`872` Token (−96.8%)** |
| **Spider 2.0-Lite Local-135** (`qwen4-max` · `v1` 关闭思考) | `77 / 135 (57.0%)` | Strict `62 / 135 (45.9%)` | 均 `5.13` 步 · `17.81s` · `¥6.92` |
| **Spider 2.0-Lite Local-135** (**`qwen4-max` · `v1` 流式思考**) | **`90 / 135 (66.7%)`** (**+9.7 pp**, $p=0.0072$) | Strict **`78 / 135 (57.8%)`** (**+11.9 pp**, $p=0.0037$) | 均 **`4.33` 步** · `23.18s` · **`¥7.19` (+3.9%)** · `99.3%` 可执行 |
| **Olist `medium-19` 跨模型护栏升级** (`qwen-plus` 改造前→后) | `42.1% →` **`57.9%` (+15.8 pp)** | 解除 `output_locked` 死锁 + Sanity Gate | 均耗时 **−38.5%** · 成本 **−25.0%** · 0 超时 |

*(另完成 5 组 Verifiable RSI 离线语义构建与 Push vs Pull 严格消融：Pull 模式较 Push 降低单步上下文负载 **−20.1%** 且 0 退化，并反向实证离线物理库无法替代受治理的 Business Ontology 业务口径。)*

详细误差剖析（含 `OL037`/`OL077` 边界、二阶归因方向性差异、Push vs Pull 消融与 135 题按库拆解）见 [`docs/EVALUATION.md`](docs/EVALUATION.md)，架构取舍见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，面试复盘故事见 [`docs/INTERVIEW_STORIES.md`](docs/INTERVIEW_STORIES.md)。

---

## 30 秒零依赖快速体验（无需 API Key、无需下载外部数据集）

```bash
# 1. 创建 Python 3.12 环境并安装依赖
python3.12 -m venv .venv
.venv/bin/pip install -e ".[test]"

# 2. 运行全量单元、架构物理隔离与 AST 红队绕过防御测试
.venv/bin/pytest -q

# 3. 1 秒生成内置高保真电商仿真数仓（含预埋 1:N 多支付单、SP 家居类目异动与黑五事件）
.venv/bin/python scripts/seed_demo.py --output var/olist.duckdb --overwrite

# 4. 启动 Web 工作台（默认支持零模型体验：主动巡检归因、飞书卡片预览、确定性指标编译、AST 多租户切换）
CHATBI_DATABASE=var/olist.duckdb .venv/bin/uvicorn --factory chatbi.api.app:create_app --host 127.0.0.1 --port 8010
```

打开浏览器访问 `http://127.0.0.1:8010`：
- **无需配置大模型 Key**：点击顶部 **「🔍 立即巡检」** 即可体验四层业务本体扫描、黑五大促回调自动静默降噪、二阶正交根因拆解（定位 `SP -> cama_mesa_banho`）及右侧 **飞书交互卡片 JSON 预览**；也可调用 `POST /api/v1/query/plan` 验证多租户 AST RLS 隔离。
- **开启自然语言流式对话**：复制 `.env.example` 配置企业/测试兼容模型凭据（`ENTERPRISE_LLM_API_KEY` / `ENTERPRISE_LLM_API_BASE` / `ENTERPRISE_LLM_MODEL`），切换到 **「💬 交互问数与归因」** 体验 SSE 实时推理流、Skill 固化与防投毒 Badcase 飞轮。

---

## 使用真实 Olist 公开数仓复现实验

```bash
# 导入 Kaggle Olist 9 张原始 CSV（只读导入，自动将金额转为精确 DECIMAL(18,2)）
.venv/bin/chatbi import-olist --raw-dir /path/to/olist/csv --output var/olist_full.duckdb

# 运行离线检索层消融评测（BM25 vs Subword Vector vs Hybrid RRF + 外键图闭包）
PYTHONPATH=src .venv/bin/python scripts/eval_retrieval.py

# 运行开发集问数消融或后验根因召回审计
.venv/bin/python -m chatbi_eval.run_eval --database var/olist_full.duckdb --split dev --version clear --limit 5 --output var/runs/dev-smoke
PYTHONPATH=src .venv/bin/python scripts/audit_d6_root_cause.py --database var/olist_full.duckdb
```

---

## 目录结构

```text
├── assets/
│   ├── knowledge/                  # 跨源 Markdown 经营规则手册与大区 CSV 映射表
│   └── semantics/                  # 指标契约、外键粒度图、四层业务本体与模型能力目录 (model_catalog.yaml)
├── docs/
│   ├── ARCHITECTURE.md             # 核心架构设计与工程权衡
│   ├── EVALUATION.md               # 内域 612 例消融、Spider 2.0-Lite 135/135 全量评测与误差分析
│   ├── INTERVIEW_STORIES.md        # 8 个踩坑实战故事、高频追问与简历文案模板
│   └── INTERVIEW_NOTES.md          # 核心技术深挖 Q&A
├── evaluation/
│   ├── frozen/v1/                  # 冻结问数基准 (dev 48 / test 30) 与 SHA-256 清单
│   ├── investigation/v2/           # 冻结异动归因基准 (dev 32 / holdout 16)
│   └── results/                    # 归档实验汇总、多模型路由、Spider 2.0-Lite 135 题与 RSI 消融结果
├── scripts/
│   ├── seed_demo.py                # 零外部依赖 1 秒生成仿真 Olist DuckDB 数仓
│   ├── eval_retrieval.py           # 内域检索召回率与外键图连通率消融脚本
│   ├── eval_spider2_lite.py        # Spider 2.0-Lite 398 表检索消融脚本（含 sqlite_master 补抽）
│   ├── eval_spider2_e2e.py         # Spider 2.0-Lite Local-135 官方多答案 CSV 端到端评测脚本
│   ├── eval_model_routing.py       # 跨模型分层配对与复杂度路由评测脚本
│   └── audit_d6_root_cause.py      # 异动归因一阶/二阶根因命中率 Oracle 审计脚本
├── src/
│   ├── chatbi/                     # 产品核心引擎（严禁导入任何评测模块）
│   │   ├── api/                    # FastAPI SSE 流、Checkpoint Resume、/metrics、/mcp、scrypt + HMAC 认证
│   │   ├── context/                # 中英分词 BM25、分批稠密向量/缓存、RRF 融合与外键最短路径闭包
│   │   ├── engine/                 # DuckDB/PG 执行器、脱敏画像、零拷贝 AST RLS、Column RBAC、SQLite WAL
│   │   ├── guardrails/             # 语义编译器、三档 AST 护栏 (sql_ast.py)、后置审计 (sanity.py) 与交付契约
│   │   ├── mcp_server.py           # 标准 JSON-RPC 2.0 MCP Server（含 validate_sql 干跑防火墙）
│   │   ├── model_router.py         # 多模型能力目录、Pydantic 判别联合校验与熔断路由
│   │   ├── observability.py        # OpenTelemetry 兼容 Trace Span 与 Prometheus 指标注册表
│   │   ├── notifications/          # 可插拔通知中心与飞书双向交互卡片 / WebSocket
│   │   ├── ontology/               # 四层业务本体模型与 Verifiable RSI 自动构建器 (bootstrapper.py)
│   │   ├── orchestration/          # 3 层复杂度路由、OOD/歧义门控、可控 ReAct (Tool Masking) / 假设归因 / Skill
│   │   └── proactive/              # 两级主动看护、子空间暗雷扫描与多模态深度研究
│   └── chatbi_eval/                # 进程隔离评测器、二分图表对齐判分与统计置信区间
└── tests/                          # 70 项离线测试：架构隔离、AST 红队、MCP/护栏灰度、断点续传、路由、RSI 与分层检索
```
