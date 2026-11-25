# ChatBI Agent: Verifiable Analytics & Root-Cause Investigation

面向企业级数据分析场景的**可验证问数（Text2SQL / Semantic Compilation）与自主异动归因（Autonomous Root-Cause Investigation）Agent**。

本项目围绕 AI Agent 应用工程中的四个核心痛点设计：
1. **固定流程 vs 自主循环的准确率-成本权衡**：手写单步可控 Agent Harness（支持与 LangGraph 状态机等价对照），通过自适应路由器协同 **确定性指标/跨期编译（Fast Path）** 与 **假设驱动正交下钻归因（Deep Investigation Loop）**。
2. **动态上下文与非结构化口径检索（Hybrid RAG）**：采用 **Okapi BM25 + Dense Embedding + RRF（倒数秩融合）+ 外键图闭包补全（FK Graph Closure）**，动态召回相关表结构、指标契约与 Markdown 经营手册行级证据。
3. **防幻觉 SQL 静态护栏与交付契约解耦**：基于 `sqlglot` 语法树与声明式实体粒度元数据，在执行前拦截 **跨 CTE/子查询的 1:N 多事实表连接乘法放大（Chasm Trap）**、必选状态过滤缺失及 Top-N 截断二次重排；大结果表存储于 SQLite WAL Artifact 库，向模型仅暴露轻量指针与预览。
4. **严格防泄漏的评测驱动开发（Eval-Driven Engineering）**：产品代码（`src/chatbi`）与评测进程（`src/chatbi_eval`）物理隔离，支持配对 Exact McNemar 检验、Bootstrap 95% 置信区间及 D6 三组归因消融实验。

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
# 企业服务端模式使用独立 ENTERPRISE_LLM_* 环境变量
.venv/bin/chatbi serve --database var/olist.duckdb --port 8010
```

打开 `http://127.0.0.1:8010` 即可切换编排模式与租户行权限（HQ 全量 / 东南区 SP+RJ / 圣保罗单州），实时观察 SSE 推理步骤流、SQL 护栏校验与 Hybrid RAG 行号引用。

### 4. 运行隔离评测基准（需在本机 `.env` 配置模型密钥）

```bash
# Exp-1：开发集（48题）与冻结保留集（30题，需显式 --final-test）多策略消融
.venv/bin/python -m chatbi_eval.run_eval \
  --database var/olist.duckdb --split dev --version clear \
  --arms raw_react_text fixed_workflow adaptive_agent_hybrid \
  --output var/runs/exp1-dev-clear

# 代码与配置完全冻结后，运行未见保留测试集（clear & amb）
.venv/bin/python -m chatbi_eval.run_eval \
  --database var/olist.duckdb --split test --final-test --version clear \
  --arms raw_react_text fixed_workflow adaptive_agent_hybrid \
  --output var/runs/exp1-test-clear

# Exp-2（D6）：经营异动归因三组对照（单次查总结 vs 机械全维度遍历 vs 假设驱动自主下钻）
.venv/bin/python -m chatbi_eval.run_d6 \
  --database var/olist.duckdb --split dev \
  --arms query_summarize fixed_drilldown autonomous \
  --output var/runs/exp2-d6-dev
```

---

## 详细设计文档

- [架构设计与关键技术取舍](docs/ARCHITECTURE.md)
- [评测协议、历史迭代审计与消融实验指南](docs/EVALUATION.md)
