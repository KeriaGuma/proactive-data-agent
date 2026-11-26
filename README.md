# ChatBI Agent: Verifiable Analytics & Root-Cause Investigation

面向企业级数据分析场景的**可验证问数（Text2SQL / Semantic Compilation）与自主异动归因（Autonomous Root-Cause Investigation）Agent**。

本项目围绕 AI Agent 应用工程中的四个核心问题构建并完成保留测试集实测验证：
1. **固定流程 vs 自主循环的准确率-成本边界**：手写单步可控 Agent Harness（支持与 LangGraph 状态机等价对照），通过自适应路由器协同 **确定性指标/跨期编译（Fast Path）** 与 **假设驱动正交下钻归因（Deep Investigation Loop）**。
2. **动态上下文与非结构化口径混合检索（Hybrid RAG）**：采用 **Okapi BM25 + Dense Embedding + RRF（倒数秩融合）+ 外键图最短路径闭包（FK Graph Closure）**，动态召回表结构、指标契约与 Markdown 经营手册行级证据，在单轮问数上降低 **27%~33% Token 消耗**。
3. **防幻觉 SQL 静态护栏与行列权限隔离**：基于 `sqlglot` 语法树与声明式实体粒度元数据，在执行前拦截 **跨 CTE/子查询的 1:N 多事实表连接乘法放大（Chasm Trap）**、必选状态过滤缺失、敏感 PII 列越权访问（Column RBAC）与 Top-N 截断二次重排，并为非聚合明细自由 SQL 自动注入 `LIMIT 1000`；大结果表存储于 SQLite WAL Artifact 库，向模型仅暴露轻量引用与预览。
4. **可执行技能沉淀与 Badcase 在线飞轮**：支持将验证通过的问数或二阶归因路径一键固化为 **Executable Skill / SOP**（后续按新日期 **0 次模型调用** 确定性重放，实时套用调用者 AST 行/列权限），并支持前端结果卡片点踩纠错后实时回流至 Hybrid RAG Few-shot 样本库与自动 ECharts 图表渲染。
5. **严格防泄漏的评测驱动开发（Eval-Driven Engineering）**：产品代码（`src/chatbi`）与评测进程（`src/chatbi_eval`）物理隔离，基于 9 表 / 41.5 万行核心交易事实表（全库 155 万行）的公开电商数仓构建 126 道独立任务（含 46 道封存保留题），完成 **612 次真实模型消融评测**。

---

## 核心实验结果摘要（Model: `deepseek-flash`）

### Exp-1：单轮与多轮澄清问数基准（`dev` 48 题 + 首次解封保留集 `test` 30 题）

| 数据集与版本 | 对照组 | 端到端准确率 | 平均 Token / 题 | 预算耗尽数 | 清晰题误反问 | 相对基线统计检验 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`test` 保留集 · 清晰版** (30 题) | `raw_react_text` (全量上下文自由SQL) | 30/30 (100.0%) | 27,610 | 0 | 0 | 基线 |
| **`test` 保留集 · 清晰版** (30 题) | `fixed_workflow` (五节点固定流程) | 26/30 (86.7%) | 15,462 | 0 | 1 | −13.33 pp ($p=0.125$) |
| **`test` 保留集 · 清晰版** (30 题) | **`adaptive_agent_hybrid` (本方案)** | **28/30 (93.3%)** | **18,473 (−33.1%)** | **0** | **0** | −6.67 pp ($p=0.50$，无显著差异) |
| **`dev` 开发集 · 歧义版** (48 题) | `raw_react_text` | 5/48 (10.4%) | 56,721 | 28 | — | 基线 |
| **`dev` 开发集 · 歧义版** (48 题) | `fixed_workflow` | 3/48 (6.3%) | 26,074 | 0 | — | −4.17 pp ($p=0.688$) |
| **`dev` 开发集 · 歧义版** (48 题) | **`adaptive_agent_hybrid` (含歧义门控)** | **15/48 (31.3%)** | **40,417 (−28.7%)** | **14** | — | **+20.83 pp ($p=0.00195$，显著提升)** |
| **`test` 保留集 · 歧义版** (30 题) | `raw_react_text` | 6/30 (20.0%) | 57,588 | 18 | — | 基线 |
| **`test` 保留集 · 歧义版** (30 题) | `fixed_workflow` | 0/30 (0.0%) | 25,390 | 0 | — | −20.00 pp ($p=0.031$) |
| **`test` 保留集 · 歧义版** (30 题) | **`adaptive_agent_hybrid` (含歧义门控)** | **11/30 (36.7%)** | **40,192 (−30.2%)** | **8** | — | **+16.67 pp** (95% CI `[0.0, +36.67]`) |

### Exp-2（D6）：经营异动归因三组消融基准（`dev` 32 题 + 保留集 `holdout` 16 题）

| 数据切分（异动调查子集） | 调查策略组 | 独立数值与边界核验通过率 | 异动题平均查库次数 | 二阶正交子集下钻覆盖 | 可证伪假设检验覆盖 | 平均 Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`dev` 32 题** (含 19 道异动题) | `query_summarize` (单次查总数总结) | 32/32 (100%) | 3.79 | 0 / 19 | 0 / 19 | 700 |
| **`dev` 32 题** (含 19 道异动题) | `fixed_drilldown` (机械遍历全部一维分组) | 32/32 (100%) | 6.79 | 0 / 19 | 0 / 19 | 1,515 |
| **`dev` 32 题** (含 19 道异动题) | **`autonomous` (假设驱动自适应下钻)** | **32/32 (100%)** | **6.63** | **19 / 19 (100%)** | **19 / 19 (100%)** | 22,961 |
| **`holdout` 16 题** (含 10 道异动题) | `query_summarize` | 16/16 (100%) | 3.60 | 0 / 10 | 0 / 10 | 725 |
| **`holdout` 16 题** (含 10 道异动题) | `fixed_drilldown` | 16/16 (100%) | 6.60 | 0 / 10 | 0 / 10 | 1,503 |
| **`holdout` 16 题** (含 10 道异动题) | **`autonomous` (假设驱动自适应下钻)** | **16/16 (100%)** | **6.10** | **8 / 10 (非稀疏 8/8)** | **10 / 10 (100%)** | 23,195 |

> **关键结论**：在保留集 `holdout` 上，`autonomous` 比机械一维遍历（`fixed_drilldown`）**平均少用 0.5 次数据库查询**（遇到零订单稀疏州自动在一阶停止，避免无效扫描），同时在全部 8 道非稀疏异动任务上完成了固定工作流无法触达的 **二阶正交子集根因下钻（如 `category -> seller_state`）与 100% 假设检验闭环**。完整失败分类与权衡分析见 [docs/EVALUATION.md](docs/EVALUATION.md)。

---

## 系统架构

```mermaid
flowchart TD
    Client["Web SSE Workbench / CLI"] --> API["FastAPI SSE Stream (/api/v1/chat/stream)"]
    API --> Router["AdaptiveOrchestrator (双速意图路由)"]
    Router --> Gate["AmbiguityGate (状态驱动歧义槽位核验)"]
    Gate --> Fast["Runtime / 5-Node Workflow (单步查询与两期对比)"]
    Gate --> Deep["InvestigationRuntime (两因素分解 + 假设检验 + 正交子集下钻)"]
    Fast --> RAG["HybridRetriever (BM25 + Embedding + RRF + 外键闭包)"]
    Deep --> RAG
    Fast --> Guard["Guardrails: Semantic Compiler + sqlglot AST Fan-out Checker + OutputContract"]
    Deep --> Guard
    Guard --> Engine["Engine: DuckDB/PG AST Row-Level Security + Deterministic Cache + SQLite WAL Store"]
```

核心模块结构（共 20 个高内聚模块）：

- [`src/chatbi/orchestration/`](src/chatbi/orchestration/)：自适应路由器（`router.py`）、歧义槽位门控（`ambiguity.py`）、手写 ReAct 循环（`runtime.py`）、五节点 Workflow 与 LangGraph 对标器（`workflow.py`）、假设驱动异动调查器（`investigation.py`）。
- [`src/chatbi/context/`](src/chatbi/context/)：中英混合分词 BM25（`bm25.py`）、带 SQLite SHA-256 缓存的稠密向量客户端与离线确定性向量器（`embeddings.py`）、RRF 混合检索与外键最短路径闭包（`hybrid_rag.py`）、跨源 Markdown+CSV 对平校验（`sources.py`）。
- [`src/chatbi/guardrails/`](src/chatbi/guardrails/)：指标契约编译器（`semantics.py`）、两期 `FULL OUTER JOIN` 对比编译器（`comparison.py`）、声明式 `sqlglot` 扇出与口径护栏（`sql_ast.py`）、交付契约转换器（`output.py`）。
- [`src/chatbi/engine/`](src/chatbi/engine/)：只读仓库连接与 AST 级多租户行权限注入（`database.py`）、执行层确定性归一化缓存（`cache.py`）、SQLite WAL 状态与产物存储（`storage.py`）。
- [`src/chatbi_eval/`](src/chatbi_eval/)：子进程隔离评测器（`harness.py`）、二分图容差判分器（`judge.py`）、配对统计检验（`stats.py`）、单轮/歧义评测入口（`run_eval.py`）与 D6 异动归因三组对照入口（`run_d6.py`）。

---

## 快速开始

### 1. 安装依赖与运行全量离线测试

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest -q
```

### 2. 导入公开电商数据集（Olist）并执行无模型验证查询

```bash
.venv/bin/chatbi import-olist --raw-dir /path/to/olist/csv --output var/olist.duckdb

# 编译执行单指标查询（支持通过 --scope 测试零拷贝 AST 行级权限隔离）
.venv/bin/chatbi query --database var/olist.duckdb \
  --plan '{"metric":"item_sales","start":"2018-06-01","end":"2018-08-01","dimensions":["month"]}' \
  --scope SP RJ
```

### 3. 启动实时 SSE 流式工作台

```bash
.venv/bin/chatbi serve --database var/olist.duckdb --port 8010
```

---

## 详细设计文档与实验总账

- [架构设计与关键技术取舍](docs/ARCHITECTURE.md)
- [评测协议、真实实验结果与误差拆解](docs/EVALUATION.md)
- [评测汇总 JSON 归档](evaluation/results/)
