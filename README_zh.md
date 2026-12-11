# Proactive Data Agent：企业级主动归因数据智能体与 MCP 安全护栏系统

[English](README.md) | [中文说明](README_zh.md)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20%2B%20MCP-009688?logo=fastapi&logoColor=white)](src/chatbi/api/app.py)
[![Tests](https://img.shields.io/badge/Tests-70%20项离线与红队测试-2563eb)](tests/)
[![Benchmark](https://img.shields.io/badge/Spider%202.0--Lite-66.7%25%20(90%2F135)-16a34a)](docs/EVALUATION.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

面向企业级数据分析场景的 **两级主动看护数据智能体（Two-Stage Proactive Sentinel + Business Ontology）** 与 **可验证问数 / 自主二阶归因引擎**。本项目在物理隔离的防泄漏评测框架下完成 **内域 Olist 612 例消融实验（含首次解封保留集）** 与 **外部 Spider 2.0-Lite 432 表检索 + Local SQLite 全量 135/135 端到端实测**，并将 AST 安全护栏封装为可插拔的 **JSON-RPC 2.0 MCP 查数防火墙**。

---

## 实时工作台预览（无需 API Key，30 秒本地跑通）

![Proactive Data Agent 工作台预览](docs/assets/workbench_demo.png)

*内置零模型演示模式：两级主动异动扫描、黑五大促事件日历自动降噪、二阶正交根因拆解（`SP → cama_mesa_banho`）、AST 多租户 RLS 切换、Trace 瀑布流与飞书交互卡片实时预览。*

---

## 核心成果与外部基准实测

![Spider 2.0-Lite 基准实测](docs/assets/spider2_benchmark.svg)

1. **百表级生产分层检索（`-96.8%` DDL Token，`95.8%` 全表集召回）**（[`src/chatbi/context/hybrid_rag.py`](src/chatbi/context/hybrid_rag.py)）
   - 构建 **L0 RBAC 权限前置过滤（防外键越权桥接）→ L1 层级域路由 → L2 BM25/稠密向量宽粗排 + `gte-rerank-v2` 精排与动态分数截断 → L3 RSI 隐式外键闭包与宽表列剪枝 → L4 运行时 `inspect_schema` 补表**。
   - 在 **Spider 2.0-Lite 30 库 432 张真实企业表**上将 `27,255` DDL Token 压缩至 **`872` Token（`-96.8%`）**，全表集召回从平铺 Top-10 的 `66.7%` 提升至 **`95.8%`**（单表 `98.7%`，`top_k=20` 达 `100%`）。
2. **Spider 2.0-Lite Local-135 全量 Pass@1（`66.7%` Official EX / `99.3%` 可执行）**（[`scripts/eval_spider2_e2e.py`](scripts/eval_spider2_e2e.py)）
   - 对齐官方 328 个多等价答案 CSV（零人工口径泄漏、单路径 8 步上限、0 多数投票）。开启流式思考（`budget=2048`）后，`qwen4-max` 从 `57.0% (77/135)` 跃升至 **`66.7% (90/135)`**（`+9.7 pp`，Exact McNemar $p=0.0072$），Strict EX 达 **`57.8% (78/135)`**（`+11.9 pp`，$p=0.0037$），总费仅微增 `+3.9%`（`¥6.92 → ¥7.19`，单题 `¥0.053`）。
3. **防幻觉 `sqlglot` AST 静态护栏 + Drop-in MCP 查数防火墙**（[`src/chatbi/guardrails/sql_ast.py`](src/chatbi/guardrails/sql_ast.py) / [`src/chatbi/mcp_server.py`](src/chatbi/mcp_server.py)）
   - 执行前静态拦截跨 CTE/子查询的 **1:N 多事实表连接扇出（Chasm Trap）**；基于 AST 重写实现零拷贝 **多租户行级隔离（RLS，阻断同名 CTE 遮蔽攻击）** 与 **敏感 PII 列级 RBAC（阻断 `SELECT *`、整行结构体与 `COLUMNS()` 通配）**。
   - 封装为标准 **JSON-RPC 2.0 MCP Server**（`POST /api/v1/mcp` + stdio），支持 `observe / standard / strict` 三档护栏灰度，Cursor / Claude Desktop / LangGraph 可直接复用 `validate_sql` 与安全查数而不交出 Prompt 控制权。
4. **生产可靠性、两级主动看护与飞书协同**（[`src/chatbi/proactive/`](src/chatbi/proactive/) / [`src/chatbi/notifications/feishu_bot.py`](src/chatbi/notifications/feishu_bot.py)）
   - SQLite WAL 每步 Checkpoint 断点续传（`POST /api/v1/chat/resume`）、查询幂等、SSE 断连主动取消上游推理、OpenTelemetry 兼容 Trace Span 与 Prometheus `/api/v1/metrics`。
   - L1 零 Token 异常巡检（动态水位 + Z-Score + 子空间暗雷扫描 + 四层业务本体事件日历降噪）→ L2 深度归因与可执行 Skill 固化（换时间窗 **0 次模型调用**确定性重放），支持飞书双向交互卡片机器人。

---

## 四个反常识的受控消融发现

![受控消融实验发现](docs/assets/ablation_findings.svg)

| 发现 | 受控实验证据 | 工程结论 |
| :--- | :--- | :--- |
| **1. 单轮中途切大模型反跌至 `37.5%`** | `flash → max` 中途升档反低于单独 `qwen-plus`（`87.5%`）：小模型静默语义错不触发报错，且大模型继承脏上下文产生**锚定偏差**并击穿 KV Cache。 | 改为 **3 层任务级整轮锁定路由 + Clean-Slate 干净重跑**（`medium-19` 准确率 **+15.8 pp**，耗时 **-38.5%**，成本 **-25%**）。 |
| **2. 离线语义全量 Push 进 Prompt 反掉 `14.3 pp`** | 离线 Verifiable RSI 规则全量 Push 时，`qwen4-max` 从 `71.4% (15/21)` 跌至 `57.1% (12/21)`（`+32.5%` 上下文税 + 早停自满）。 | 改为 **50 Token 索引 + `lookup_verified_semantics` 按需 Pull**：单步负载降 **20.1%** 且 0 退化。 |
| **3. 固定流程二阶归因 `0%` vs 自主 Agent `89.3%`** | Exp-2（`v2` 48 题与 `v3` 100 题严格时间切分）三组对照中，固定全维下钻一阶 `100%` 但二阶交叉根因 **`0%`**；假设驱动 `InvestigationRuntime` 在 `v3` 达 **`82.5%` dev / `89.3%` holdout**（`Adtributor@3: 89.3%`），且查库更少（`5.57` vs `6.47`）、`100%` 达标 30s SLA。 | 简单问数走确定性 Fast Path，仅在固定流程存在可证明能力缺口的复杂归因引入自主循环。 |
| **4. 静态前缀缓存实现 `94.4%–96.0%` KV 命中** | 将静态 Schema/规则前置固定、动态 RAG 后置（`cached_planned`），`dev` 清晰集达 **`100% (48/48)`**（保留集 `93.3%`），等效计费降 **58.1%–74.9%**。 | 上下文工程必须围绕 Prompt Prefix Cache 稳定性设计，避免每轮改写前缀。 |

---

## 开箱即用的 MCP 查数防火墙

任何外部 Agent（Cursor / Claude Code / LangGraph）都可以直接通过 JSON-RPC 2.0 调用 `validate_sql` 对生成的 SQL 做干跑预检（返回作用域/行号级 Chasm Trap 与权限改写建议）：

```bash
# 1. 启动服务（暴露 POST /api/v1/mcp）
CHATBI_DATABASE=var/olist.duckdb .venv/bin/uvicorn --factory chatbi.api.app:create_app --host 127.0.0.1 --port 8010

# 2. 调用 MCP validate_sql 拦截 1:N 多事实表扇出 SQL
curl -s http://127.0.0.1:8010/api/v1/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
    "params": {
      "name": "validate_sql",
      "arguments": {
        "sql": "SELECT SUM(i.price) FROM orders o JOIN order_items i ON o.order_id = i.order_id JOIN order_payments p ON o.order_id = p.order_id",
        "guardrail_mode": "strict"
      }
    }
  }'
```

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

    subgraph Interactive["L2 交互式双速编排层 (FastAPI SSE)"]
        User["用户提问 / 飞书卡片 / 外部 MCP 客户端"] --> Auth["scrypt 鉴权 · HMAC 会话 · 租户 Scope"]
        Auth --> Router["3 层任务路由 & 歧义门控"]
        Router -->|确定性问数| Fast["Fast Path: 语义编译 / 受控 ReAct"]
        Router -->|复杂异动归因| Deep["Deep Path: InvestigationRuntime 假设注册与二阶下钻"]
        RAG["4 层生产分层检索 (RBAC → 域路由 → Rerank → 外键闭包)"] --> Fast & Deep
    end

    subgraph Engine["可验证执行与 AST 安全护栏层"]
        Fast & Deep & OntRCA --> Guard["sqlglot AST 护栏: 1:N 扇出拦截 · 状态校验 · 交付契约"]
        Guard --> RLS["零拷贝 AST 行级隔离 (RLS) + Column RBAC + 明细 LIMIT"]
        RLS --> DB[("DuckDB / PostgreSQL 只读数仓 + SQLite WAL Checkpoint 库")]
    end
```

---

## 核心评测结果摘要

> 防泄漏规范：`src/chatbi` 与 `src/chatbi_eval` 物理隔离（由 [`tests/test_architecture_isolation.py`](tests/test_architecture_isolation.py) 强制校验）；开发仅在 `dev` 进行，代码冻结后一次性解封保留集 `test.jsonl`（30 题）与 `holdout.jsonl`（16 题）。

| 评测任务与配置 | 核心指标 | 严格指标 / 对比增益 | 效率与成本 |
| :--- | :---: | :---: | :--- |
| **Spider 2.0-Lite 432 表分层检索** (30 库) | 单表 **`98.7%`**（Top-20 `100%`） | 全表集 **`95.8% (23/24)`**（**+29.1 pp**） | `27,255 → 872` Token（**-96.8%**） |
| **Spider 2.0-Lite Local-135** (`qwen4-max` · 关闭思考) | `57.0% (77/135)` Official EX | Strict `45.9% (62/135)` | `5.13` 步 · `17.81s` · `¥6.92` |
| **Spider 2.0-Lite Local-135** (**`qwen4-max` · 流式思考**) | **`66.7% (90/135)` Official EX** | Strict **`57.8% (78/135)`**（**+9.7 pp**, $p=0.0072$） | **`4.33` 步** · `23.18s` · `¥7.19` (+3.9%) · `99.3%` 可执行 |
| **Olist 清晰集 `dev` / `test`** (`cached_planned` / `hybrid`) | **`100% (48/48)`** / **`93.3% (28/30)`** | KV Cache 命中 **94.4%–96.0%** | 原始 `-33.1%` / 等效计费 `-74.9%` |
| **Olist 歧义集 `dev` / `test`** (`adaptive_agent_hybrid`) | **`31.3%`** / **`36.7%`** | **+20.8 pp** ($p=0.00195$) / **+16.7 pp** | Token 降 `28.7%–30.2%` |
| **Olist Exp-2 二阶归因 (`v2` 48 / `v3` 100 题)** (`autonomous` vs `fixed_drilldown`) | **`v3`：`82.5%` dev / `89.3%` holdout**（`Adtributor@3: 89.3%`） | 对比固定流程 **`0.0%`**（`v2`：`86.7%` / `62.5%`） | **`98.8%` 数字溯源** · `P95 27.25s`（100% SLA）· `¥0.165`/次 |
| **Olist Exp-2 `v3` 多 Agent 并发 + 独立 Verifier** (`holdout` 40 题) | **`96.4%` D2 Hit@1** · **`86.9%` Recall@3** | 多因召回 **4.06×** 对比单 Agent（`21.4%`） | **`99.0%` 数字溯源 · `90.0%` 红线** · **`¥0.043`/次 (-74.1%)** |
| **Olist `medium-19` 跨模型修复** (`qwen-plus`) | `42.1% →` **`57.9%`** | **+15.8 pp**，0 超时 | 耗时 **-38.5%** · 成本 **-25.0%** |

详细误差剖析见 [`docs/EVALUATION.md`](docs/EVALUATION.md)，架构取舍见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

---

## 30 秒零依赖快速体验（无需 API Key）

```bash
# 1. 创建 Python 3.12 环境并安装依赖
python3.12 -m venv .venv
.venv/bin/pip install -e ".[test]"

# 2. 运行全部 70 项离线单元、架构隔离与 AST 红队防御测试
.venv/bin/pytest -q

# 3. 1 秒生成内置高保真电商仿真数仓
.venv/bin/python scripts/seed_demo.py --output var/olist.duckdb --overwrite

# 4. 启动 Web 工作台（默认支持零模型体验：主动巡检、飞书卡片预览、AST RLS 切换）
CHATBI_DATABASE=var/olist.duckdb .venv/bin/uvicorn --factory chatbi.api.app:create_app --host 127.0.0.1 --port 8010
```

打开浏览器访问 `http://127.0.0.1:8010` 即可体验；复制 `.env.example` 为 `.env` 配置任意 OpenAI 兼容模型即可开启流式交互问数与深度研究。

---

## 许可协议

基于 [MIT License](LICENSE) 开源。
