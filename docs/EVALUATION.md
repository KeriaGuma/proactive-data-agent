# 评测体系、历史归因演进与实验运行指南

## 1. 防泄漏评测原则

1. **进程级物理隔离**：`src/chatbi` 不导入任何 `src/chatbi_eval` 模块（由 `tests/test_architecture_isolation.py` 静态 AST 检查强制保障）。评测器通过子进程 `python -m chatbi.cli worker` 仅向 Agent 传入自然语言问题与模拟用户回复；标准参考 SQL 仅在 Agent 终止交付后由父进程独立执行比对。
2. **严格表判分与二分图对齐**：清晰版（`clear`）按明确列名对齐；歧义版（`amb`）采用保持重复度的二分图最大匹配对齐列值，结合 `Decimal` 相对/绝对容差判定数值一致。
3. **配对统计显著性**：所有多组对照统一报告配对差值、双侧 Exact McNemar $p$ 值及 4,000 次配对 Bootstrap 95% 置信区间，严禁将开发集调优结果冒充未见泛化准确率。

## 2. 开发集五轮工程归因演进（Olist `dev` 48 题）

在重构前的五轮控制变量实验中，通过反事实失败审计定位并解决了以下核心瓶颈：

| 迭代阶段 | 实验设计 | 关键观测指标（`dev` 48 题） | 定位根因与架构改进 |
| :--- | :--- | :--- | :--- |
| **Round 2** | `Workflow` vs `Agent` × `Text` vs `Checked`（384 案例） | `agent_checked` 清晰版仅 **32/48 (66.7%)**，较 `agent_text` (42/48) 显著下降 −20.83 pp ($p=0.00635$)；歧义版仅 **12/48 (25.0%)** | 150 例失败审计发现 **78 例死于附加列/列名不匹配**，且自主 Agent 在歧义问题上漏反问直接盲猜口径。 |
| **Round 3** | 引入查询前绑定的交付契约 `OutputContract` | 修正 `ORDER BY` 序号与编译实体别名映射后提升至 **43/48 (89.6%)** | 解决了列名与投影错误，但暴露出单独声明契约与重复读取上下文消耗过多步数预算。 |
| **Round 4** | 上下文按需装配 + 来源列映射（`bindings`）与交付要求分离 | 准确率 **45/48 (93.8%)**，单题平均总 Token **下降 33.3%**，调用步数 **下降 15.3%** | 消除了重复读取与单独声明工具调用，多轮追问探针 9/9 通过（同时发现模型主动缓存复用率为 0%，驱动本次下沉为执行层确定性缓存）。 |
| **Round 5** | 单次两期对比编译 `execute_comparison` + 静态业务检查 | `planned` 达到 **48/48**（对照组 `efficient` 46/48），预算超时降至 **0 题**，Token 再降 **13.2%** | 跨期对比一次编译消除了多步对齐摩擦；本次重构进一步将静态检查升级为无特判的通用 `sqlglot` 扇出/口径护栏，并新增状态驱动歧义门控。 |

## 3. 重构后正式评测闭环协议（待本机冻结运行）

所有架构重构与 6 套离线单元/集成测试通过后，按以下顺序在本机运行正式泛化实验：

### 实验一（Exp-1）：保留测试集 `test.jsonl` 首次解封评测（`clear` + `amb`）

```bash
# 1. 先在 dev 的 amb（歧义版）上验证新增 AmbiguityGate 的歧义召回与误问率
.venv/bin/python -m chatbi_eval.run_eval \
  --database var/olist.duckdb --split dev --version amb \
  --arms raw_react_text fixed_workflow adaptive_agent_hybrid \
  --output var/runs/exp1-dev-amb

# 2. 冻结全部代码与配置后，运行封存的 30 道 test.jsonl（clear 与 amb 各跑一次）
.venv/bin/python -m chatbi_eval.run_eval \
  --database var/olist.duckdb --split test --final-test --version clear \
  --arms raw_react_text fixed_workflow adaptive_agent_hybrid \
  --output var/runs/exp1-test-clear

.venv/bin/python -m chatbi_eval.run_eval \
  --database var/olist.duckdb --split test --final-test --version amb \
  --arms raw_react_text fixed_workflow adaptive_agent_hybrid \
  --output var/runs/exp1-test-amb
```

### 实验二（Exp-2 / D6）：经营异动归因三组消融对照

对比 **单次查总结（`query_summarize`）**、**机械全维度扫描（`fixed_drilldown`）** 与 **假设驱动自主下钻（`autonomous`）** 在二阶子集根因发现、数据库查询次数与 Token 效率上的差异：

```bash
# 开发集（32 案例）与保留集（16 案例）
.venv/bin/python -m chatbi_eval.run_d6 \
  --database var/olist.duckdb --split dev \
  --output var/runs/exp2-d6-dev

.venv/bin/python -m chatbi_eval.run_d6 \
  --database var/olist.duckdb --split holdout --final-holdout \
  --output var/runs/exp2-d6-holdout
```
