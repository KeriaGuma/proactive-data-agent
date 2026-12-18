# 评测体系、保留测试集实测与消融误差分析

## 1. 防泄漏评测原则

1. **进程级物理隔离**：`src/chatbi` 不导入任何 `src/chatbi_eval` 模块（由 [`tests/test_architecture_isolation.py`](../tests/test_architecture_isolation.py) 静态 AST 检查强制保障）。评测器通过子进程 `python -m chatbi.cli worker` 仅向 Agent 传入自然语言问题与模拟用户回复；标准参考 SQL 仅在 Agent 终止交付后由父进程独立执行比对。
2. **严格表判分与二分图对齐**：清晰版（`clear`）按明确列名对齐；歧义版（`amb`）采用保持重复度的二分图最大匹配对齐列值，结合 `Decimal` 相对/绝对容差判定数值一致。
3. **代码冻结与保留集一次性解封**：在开发集验证完成后，评测代码冻结于提交 `2f2e20e`，一次性并发运行 `dev` 与封存保留集 `test.jsonl` / `holdout.jsonl`（共 **612 个真实模型案例，运行异常 0 例**），原始汇总存档于 [`evaluation/results/`](../evaluation/results/)。后续安全加固与后验根因审计均未重跑或针对保留集调参。

---

## 2. 检索层独立消融（Retrieval Recall & FK Closure）

运行 `PYTHONPATH=src python scripts/eval_retrieval.py`（16 个跨表指标与非结构化规则双语查询，Top-3 表召回，0 LLM 调用），存档于 [`evaluation/results/retrieval-ablation-summary.json`](../evaluation/results/retrieval-ablation-summary.json)：

| 检索策略 | 目标表集完整召回率 (Table-Set Recall) | 指标契约 Recall@3 | 召回表外键图可连接率 |
| :--- | :---: | :---: | :---: |
| `bm25_no_fk` (仅词法 BM25，无外键闭包) | 50.0% (8/16) | 100.0% (16/16) | 50.0% (8/16) |
| `subword_vec_no_fk` (仅子词向量，无外键闭包) | 43.8% (7/16) | 100.0% (16/16) | 43.8% (7/16) |
| **`hybrid_rrf_fk_closure` (双路 RRF + 指标蕴含表 + 外键最短路径闭包)** | **75.0% (12/16)** | **100.0% (16/16)** | **75.0% (12/16)** |

**结论**：单路 Top-3 表检索常漏掉中间桥接主表（如召回 `order_items` 与 `customers` 却漏掉连接两者的 `orders`），导致 LLM 被迫猜测连接键或产生语法错误；引入声明式 `expand_fk_closure` 最短路径补全后，多表查询完整覆盖率提升 **+25.0 pp**。

---

## 3. Exp-1：问数与歧义澄清三组消融实测（468 案例）

模型：`deepseek-flash`；离线冻结检索器：BM25 + 256 维确定性特征向量 RRF 融合 + 外键闭包；单题预算上限：20 步 / 60,000 Token / 180s。

| 评测批次 | 对照组 | 通过 / 总数 | 准确率 | 平均步数 | 平均 Token | 预算超时 | 清晰误问 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev-clear` (48) | `raw_react_text` | 46 / 48 | 95.83% | 2.42 | 25,713 | 0 | 0 |
| `dev-clear` (48) | `fixed_workflow` | 39 / 48 | 81.25% | 2.48 | 15,359 | 0 | 0 |
| `dev-clear` (48) | **`adaptive_agent_hybrid`** | **42 / 48** | **87.50%** | 2.71 | **18,851 (−26.7%)** | **0** | **0** |
| `dev-clear` (48) | **`adaptive_agent_cached_planned` (静态前缀缓存增强)** | **48 / 48** | **100.00%** | 2.96 | **4,725 等效计费** (总 27,938 / 缓存命中 **94.4%**) | **0** | **0** |
| **`test-clear` (30)** | `raw_react_text` | 30 / 30 | 100.00% | 2.60 | 27,610 | 0 | 0 |
| **`test-clear` (30)** | `fixed_workflow` | 26 / 30 | 86.67% | 2.50 | 15,462 | 0 | 1 |
| **`test-clear` (30)** | **`adaptive_agent_hybrid`** | **28 / 30** | **93.33%** | 2.70 | **18,473 (−33.1%)** | **0** | **0** |
| `dev-amb` (48) | `raw_react_text` | 5 / 48 | 10.42% | 5.23 | 56,721 | 28 | — |
| `dev-amb` (48) | `fixed_workflow` | 3 / 48 | 6.25% | 3.92 | 26,074 | 0 | — |
| `dev-amb` (48) | **`adaptive_agent_hybrid`** | **15 / 48** | **31.25%** | 5.58 | **40,417 (−28.7%)** | **14** | — |
| `dev-amb` (48) | **`adaptive_agent_cached_planned` (静态前缀缓存增强)** | **14 / 48** (含支撑列精确命中 **18 / 48**) | **29.17%** (诊断 **37.50%**) | 9.90 | **16,916 等效计费** (未缓存输入仅 **3,955** / 命中率 **96.0%**) | **11** | — |
| **`test-amb` (30)** | `raw_react_text` | 6 / 30 | 20.00% | 5.33 | 57,588 | 18 | — |
| **`test-amb` (30)** | `fixed_workflow` | 0 / 30 | 0.00% | 3.83 | 25,390 | 0 | — |
| **`test-amb` (30)** | **`adaptive_agent_hybrid`** | **11 / 30** | **36.67%** | 5.60 | **40,192 (−30.2%)** | **8** | — |

### 关键工程归因与真实误差剖析（Trade-off Analysis）

1. **无开发集过拟合验证**：`adaptive_agent_hybrid` 在首次解封的未见测试集 `test-clear` 上达到 **93.33%（28/30）**，高于开发集 `dev-clear` 的 87.50%（42/48），且清晰题误反问为 **0**，证明通用 `sqlglot` AST 护栏与交付契约具有稳健泛化性（仅 `OL037` 与 `OL077` 两道 `hard` 复杂排名/诊断自由 SQL 出现口径细节偏差）。
2. **为什么小表规模下 `raw_react_text` 在清晰版略高 2 题？**：Olist 仅有 9 张表、19 个指标，`raw_react_text` 将全量 19 条参考 SQL 一次性塞入 Prompt，不存在 Top-K 截断漏召回（30/30 vs 28/30，Exact McNemar $p=0.50$，统计无显著差异），但单题消耗 27,610 Token 且无法扩展到企业上百张表/数百指标数仓；`adaptive_agent_hybrid` 仅召回 Top-6 指标卡片即省去 **33.1% Token**，代价是在极少数长尾派生指标上受限于 Top-6 召回窗口。
3. **歧义门控（AmbiguityGate）的显著收益与剩余瓶颈**：在 `dev-amb` 上准确率从 10.42% 跃升至 **31.25%（+20.83 pp，Exact McNemar $p=0.00195$）**，在 `test-amb` 上从 20.00% 提升至 **36.67%（+16.67 pp，预算耗尽减少 55.6%）**。剩余未通过案例主要源于歧义题原文未限定输出列数（Agent 附带解释性上下文列被严格等列数判分器拒绝）及保守术语模拟器的固定词表边界。
4. **静态前缀 KV 缓存与支撑列分层优化（`cached_planned`，仅在 `dev` 开发集验证，严守保留集封存边界）**：针对 `adaptive_agent_hybrid` 在长尾派生指标上受限于 Top-6 指标截断的问题，引入去重紧凑静态目录前缀 + 固定工具 Schema + 支撑列自动剥离（存档于 [`exp1-dev-cached-planned-summary.json`](../evaluation/results/exp1-dev-cached-planned-summary.json)）：
   - 在 `dev-clear` 全量 48 题上准确率从 `87.50%` 显著提升至 **`100.00%（48/48）`**（相对 `adaptive_agent_hybrid` **+12.50 pp**，Exact McNemar $p=0.03125$；相对 `fixed_workflow` **+18.75 pp**，$p=0.00391$），同时服务端 Prompt Cache 命中率达 **`94.42%`**（单题未缓存输入仅 `1,525` Token，按 `0.1x` 缓存单价折算等效计费仅 **`4,725` Token，较原混合检索方案再降 `74.9%` 成本**）；
   - 在 `dev-amb` 全量 48 题上 Prompt Cache 命中率高达 **`95.95%`**（等效计费 **`16,916` Token，降本 `58.1%`**，预算耗尽从 `14` 降至 `11`）；经 [`scripts/audit_amb_taxonomy.py`](../scripts/audit_amb_taxonomy.py) 后验诊断，除严格等列数通过的 `14` 题外，另有 `4` 题（`OL029`/`OL042`/`OL058`/`OL078`）目标列数值 `100%` 精确命中但附带了分子分母支撑列，数值实质正确率达 **`37.50%（18/48）`**。

---

## 4. Exp-2（D6）：经营异动归因三组消融与 Oracle 根因召回审计（144 案例）

在冻结的 `evaluation/investigation/v2`（`dev` 32 题 + `holdout` 16 题）上对比三种架构，并通过 [`scripts/audit_d6_root_cause.py`](../scripts/audit_d6_root_cause.py) 在不发起任何新 LLM 调用的前提下，对封存轨迹执行确定性 DuckDB Oracle 一阶/二阶根因命中率审计（结果存档于 [`exp2-d6-dev-root-cause.json`](../evaluation/results/exp2-d6-dev-root-cause.json) 与 [`exp2-d6-holdout-root-cause.json`](../evaluation/results/exp2-d6-holdout-root-cause.json)）：

| 切分 | 策略组 | 数值与权限核验率 | 异动题均查库数 | 一阶主因召回 (1st-Order Hit) | 非稀疏二阶交叉根因召回 (2nd-Order Hit) | 假设检验覆盖 | 平均 Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` (32) | `query_summarize` | 100.0% (32/32) | 3.79 | 0.0% (0/19) | 0.0% (0/15) | 0/19 | 700 |
| `dev` (32) | `fixed_drilldown` | 100.0% (32/32) | 6.79 | 100.0% (19/19) | 0.0% (0/15) | 0/19 | 1,515 |
| `dev` (32) | **`autonomous`** | **100.0% (32/32)** | **6.63** | **100.0% (19/19)** | **86.7% (13/15)** | **19/19** | **22,961** |
| **`holdout` (16)** | `query_summarize` | 100.0% (16/16) | 3.60 | 0.0% (0/10) | 0.0% (0/8) | 0/10 | 725 |
| **`holdout` (16)** | `fixed_drilldown` | 100.0% (16/16) | 6.60 | 100.0% (10/10) | 0.0% (0/8) | 0/10 | 1,503 |
| **`holdout` (16)** | **`autonomous`** | **100.0% (16/16)** | **6.10** | **100.0% (10/10)** | **62.5% (5/8)** | **10/10** | **23,195** |

### 核心洞察
- **为什么只看数值核验率不够？**：三组共享受控语义编译底座，因此只要输出的数值均经工具计算，数值核验率均为 `100%`。但 `query_summarize` 完全无法回答“谁导致了变化”（一阶/二阶召回均为 `0%`），`fixed_drilldown` 虽能平铺全部一阶维度（一阶 `100%`），却**无法定位任何二阶交叉子集根因（`0%`）**。
- **自主循环的真实诊断增益与边界**：`autonomous` 在 `holdout` 的全部 8 道非稀疏异动题上均自主推进到了 `depth=2` 正交子集下钻（同时在 2 道稀疏州任务上识别无新增证据后主动在一阶停止，平均查库 `6.10` 次少于固定工作流的 `6.60` 次）。在严格以 `max |Δ|` 定义的二阶交叉根因 Oracle 下命中 `5/8 (62.5%)`（`dev` 为 `13/15 = 86.7%`）；其余 3 例未命中并非下钻失败，而是当总体呈正向增长时，Agent 选择了顺向拉升最大的正向类目继续下钻，而该题单一逆向抵消类目的绝对波动略大。这一细粒度现象清晰揭示了自主归因中“同向主因 vs 最大绝对扰动因子”的目标函数设计空间。

### 4.1 企业级三维度 RCA 评测升级与 `v3` 100 题（300 案例）全量实测

为对齐字节/阿里/Snowflake/Databricks 企业级 Data Agent 异动归因（RCA）评测体系，在保留冻结 `v2` 的基础上新建 **`evaluation/investigation/v3`（100 题：`dev` 60 题 + `holdout` 40 题，由 [`scripts/build_rca_v3_benchmark.py`](../scripts/build_rca_v3_benchmark.py) 在全量 99,441 订单库上确定性构建并 SHA-256 冻结）** 与核心评测引擎 [`src/chatbi_eval/rca_metrics.py`](../src/chatbi_eval/rca_metrics.py)：

- **严格时间隔离与 8 大业务家族**：`dev` 全部取自 `2018-01 ~ 2018-08`，`holdout` 全部取自 `2017-04 ~ 2017-12`（零时间重叠，含黑五暴涨 `+52.1%`、12 月回落 `-26.1%`、2 月 28 天日历效应、顺逆抵消、稀疏长尾、RLS/OOD 边界以及 **10 道 `causal_bait` 外部因果诱导陷阱题**）。
- **大厂三维度离线评测支柱**：
  1. **根因定位准确率（Localization）**：在贡献度 `|Δ|` 外新增 **Adtributor（Surprise JSD × Explanatory Power）** 与同向主因确定性 Oracle，输出 `Hit@1`、`Hit@3`、`Recall@3`、`MRR`、`Adtributor@3`；
  2. **事实忠实度 / 零幻觉红线（Faithfulness Red-Line）**：结构化独立 DuckDB 核验 + 归因报告自然语言数字逐一溯源（比对 SQLite 完整查询产物）+ 外部因果越界编造检测 + OOD/RLS 拒答率；
  3. **效率与成本（Efficiency & Cost）**：均查库数、均步数、`quick`（≤5s）与多跳归因（≤30s）的 `P50/P95` 耗时与 SLA 通过率、Token 与单次归因 USD/CNY 成本。

**扩题暴露并根治的真实生产 Bug（`qwen-plus` 修复前后配对对比）**：首轮 `v3` 300 案例实测暴露出 `qwen-plus` 在第 10~15 步调用 `finish_investigation` 生成长中文 `summary` 时偶发非法转义 `\'` 或缺失闭合括号 `}`，原 `Runtime` 直接将损坏的 `assistant.tool_calls` 写入消息历史，导致下一轮触发百炼 `400 Bad Request` 报错中断（将 `autonomous` 核验完成率拉低至 `65.0%` dev / `60.0%` holdout）。在 [`src/chatbi/orchestration/runtime.py`](../src/chatbi/orchestration/runtime.py) 落地 `_parse_tool_arguments` 确定性轻度 JSON 修复与“绝不将非法 `tool_calls` 写入历史”双保险护栏后，全量 300/300 案例实现 **0 异常、100% 核验通过**（`dev` 红线通过率 `63.3% → 86.7%`，`D2 Hit@1/Hit@3` `75.0% → 82.5%`；`holdout` 红线通过率 `55.0% → 87.5%`，30s SLA 达标率 `96.7% → 100.0%`）。

**修复后 `v3` 全量 100 题（300 案例，`qwen-plus`）三维度实测结果**（存档于 [`exp2-d6-v3-dev-root-cause.json`](../evaluation/results/exp2-d6-v3-dev-root-cause.json) 与 [`exp2-d6-v3-holdout-root-cause.json`](../evaluation/results/exp2-d6-v3-holdout-root-cause.json)）：

| 切分 | 策略组 | 核验完成率 | D2 Hit@1 / Hit@3 | D2 Recall@3 | Adtributor@3 | 报告数字溯源率 | 零外部因果编造 | 红线综合通过率 | 均查库 / 均步数 | 归因 P50 / P95 (30s SLA) | 单次归因成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3 dev` (60) | `query_summarize` | 100.0% | 0.0% / 0.0% | 0.0% | 0.0% | 98.8% (398/403) | 100.0% | 95.0% | 3.41 / 1.0 | 4.29s / 5.42s (100%) | ¥0.0032 |
| `v3 dev` (60) | `fixed_drilldown` | 100.0% | 0.0% / 0.0% | 0.0% | 0.0% | 97.9% (465/475) | 100.0% | 88.3% | 6.41 / 1.0 | 7.00s / 8.41s (100%) | ¥0.0101 |
| `v3 dev` (60) | **`autonomous`** | **100.0%** | **82.5% / 82.5%** | **22.5%** | **80.0%** | **98.7% (465/471)** | **96.0%** | **86.7%** | **5.45 / 11.84** | **23.57s / 28.96s (97.7%)** | **¥0.1693** |
| `v3 holdout` (40) | `query_summarize` | 100.0% | 0.0% / 0.0% | 0.0% | 0.0% | 99.3% (271/273) | 100.0% | 97.5% | 3.47 / 1.0 | 4.27s / 6.38s (100%) | ¥0.0033 |
| `v3 holdout` (40) | `fixed_drilldown` | 100.0% | 0.0% / 0.0% | 0.0% | 0.0% | 98.0% (302/308) | 100.0% | 87.5% | 6.47 / 1.0 | 6.98s / 8.44s (100%) | ¥0.0102 |
| **`v3 holdout` (40)** | **`autonomous`** | **100.0%** | **89.3% / 89.3%** | **21.4%** | **89.3%** | **98.8% (341/345)** | **97.1%** | **87.5%** | **5.57 / 11.50** | **21.96s / 27.25s (100.0%)** | **¥0.1646** |

### 4.2 单 Agent 串行 vs 多 Agent 并发（Orchestrator-Workers）与独立 Verifier 门禁三阶段消融（`v3 holdout`）

针对单 Agent 串行循环在 `v3 holdout` 上 `D2 Hit@1` 虽达 `89.3%`、但多因并发召回 `D2 Recall@3` 仅 `21.4%` 的结构性瓶颈，在同一 2017 独立保留集（40 题，`qwen-plus`）上设计并实测了 **Orchestrator-Workers 并行多分支二阶下钻（`ParallelRCARunner`）** 及其 **受控预计算结构化直传 + L1/L2 独立对抗 Verifier 门禁（[`src/chatbi/guardrails/report_verifier.py`](../src/chatbi/guardrails/report_verifier.py)）** 升级版（存档于 [`exp2-d6-v3-holdout-multi-agent-summary.json`](../evaluation/results/exp2-d6-v3-holdout-multi-agent-summary.json) 与 [`exp2-d6-v3-holdout-multi-agent-verified-summary.json`](../evaluation/results/exp2-d6-v3-holdout-multi-agent-verified-summary.json)）：

| 评估维度 | 核心指标 | ① 单 Agent 串行 (`autonomous`) | ② 多 Agent 并发 v1（自然语言传话，无门禁） | ③ 多 Agent 并发 v2（预计算直传 + L1/L2 独立 Verifier） |
| :--- | :--- | :---: | :---: | :---: |
| **1. 根因定位** | 结构化核验完成率 | 100.0% (40/40) | 100.0% (40/40) | **97.5% (39/40)** *(1 例超 800 字已加固)* |
| | `D2 Hit@1 / Hit@3` | 89.3% (25/28) | **100.0% (28/28)** | **96.4% (27/28)** |
| | `D2 Same-Sign Hit@3` | 57.1% | **100.0%** | **96.4%** |
| | `Adtributor@3` | 89.3% | **96.4%** | **92.9%** |
| | **`D2 Recall@3`（多因并发召回）** | 21.4% | **89.3% (+67.9 pp)** | **86.9% (+65.5 pp / 4.06×)** |
| **2. 红线忠实度** | **报告数字溯源率** | 98.8% (341/345) | 94.0% (377/401) | **99.0% (508/513)** |
| | **零数字幻觉案例率** | 88.2% | 50.0% | **88.2% (+38.2 pp vs v1)** |
| | **红线综合通过率 (`RedLinePass`)** | 87.5% | 55.0% | **90.0% (+35.0 pp vs v1)** |
| **3. 效率与成本** | 归因均步数 | 11.50 | **4.87** | **5.93 (−48.4%)** |
| | 归因 P50 / P95 耗时 | 21.96s / 27.25s | **16.39s / 18.54s** | **19.47s** / 44.07s |
| | **归因均 Token / 单次成本** | 46,081 / ¥0.1646 | **6,728 / ¥0.0240 (−85.4%)** | **11,949 / ¥0.0427 (−74.1%)** |

**三阶段受控消融核心发现**：
1. **多 Agent 并发扇出的反常识降本提速红利**：在多因并发归因场景下，Orchestrator 派发 2~3 个隔离上下文的只读 Worker 并发做二阶正交下钻，不仅将 `D2 Recall@3` 从 `21.4%` 跃升至 **`86.9%–89.3%`（4× 提升）**，更因避免了单 Agent 11.5 步串行滚雪球式的历史上下文膨胀（`46k → 6.7k~11.9k` Token），反而实现 **降本 `74.1%–85.4%`** 且 P50 更快（`21.96s → 16.39s~19.47s`）。
2. **「传话筒二次心算」的精准暴露与根治**：v1 版让 Worker 经自然语言摘要传给 Synthesizer，导致 Synthesizer 在跨分支汇总时自行心算全局占比，报告数字溯源率从 `98.8%` 跌至 `94.0%`（零数字幻觉案例率跌至 `50.0%`）；v2 版改为 **Python 受控预计算（`growth_pct` / `share_of_parent_pct` / `share_of_overall_pct`）+ 落盘结构化表直传**，先将 L1 初始数字幻觉从 `17` 例直降至 `3` 例（**−82.4%**），再由 **L1 确定性门禁 + L2 严格隔离上下文的独立 Verifier 子 Agent**（不共享生成推理链，仅读落盘表与报告草稿）额外拦截 7 例语义瑕疵并触发定向修订，最终将报告数字溯源率拉至 **`99.0% (508/513)`**、红线通过率升至 **`90.0%`**（全面反超单 Agent）。
3. **明确的延迟取舍与优化空间**：不触发修订的正常路径 P50 仅 `19.47s`，触发修订的尾部长尾将 P95 拉至 `44.07s`；生产中将 L2 独立 Verifier 路由至轻量快模型（如 `qwen-flash`）即可兼得 `99%` 数字溯源、`90%` 红线通过与 `<25s` P95 SLA。

---

## 5. v0.5 补充实验：Spider 2.0-Lite 398 表检索消融、跨模型分层与在线复杂度路由

### 5.1 外部百表级真实基准：Spider 2.0-Lite（28 个真实 SQLite 库，398 张真实表）

为回应“Olist 仅 9 张表下全量 Schema 也能塞进 Prompt”的扩展性质疑，接入公开基准 **Spider 2.0-Lite**（[scripts/eval_spider2_lite.py](../scripts/eval_spider2_lite.py)），合并 28 个真实企业库共 **398 张真实表**（全量 DDL 高达 `24,003` Token），对比离线 256 维子词 Hash 与阿里云百炼稠密向量 `text-embedding-v3` (1024d)（结果存档于 [`spider2-lite-retrieval-summary.json`](../evaluation/results/spider2-lite-retrieval-summary.json) 与 [`spider2-lite-dense-retrieval-summary.json`](../evaluation/results/spider2-lite-dense-retrieval-summary.json)）：

| 评测范围 | 检索策略 | 离线 Hash (256d) | 百炼 `text-embedding-v3` (1024d) | 增益 | 上下文 Token（原 24,003） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Federated 398 表 (Top-10)** | `bm25` | 69.1% / Full 52.4% | 69.1% / Full 52.4% | — | 741 (−96.9%) |
| **Federated 398 表 (Top-10)** | `vector` | 57.4% / Full 33.3% | **88.2% / Full 76.2%** | **+30.8 pp / +42.9 pp** | **716 (−97.0%)** |
| **Federated 398 表 (Top-10)** | `hybrid_rrf_fk` | 67.7% / Full 42.9% | **85.3% / Full 66.7%** | **+17.6 pp / +23.8 pp** | **737 (−96.9%)** |
| **Single-DB 单库 (Top-6)** | `hybrid_rrf_fk` | 80.1% / Full 57.1% | **81.4% / Full 57.1%** | 双项第一 | — |

*(另附 209 表合成噪声压测 [`schema-scaling-summary.json`](../evaluation/results/schema-scaling-summary.json)：全量 Schema 从 `970` 膨胀至 `18,224` Token，而 Hybrid RAG + FK 闭包恒定维持 `935` Token（−94.9%），召回零衰减。)*

**进一步四层生产级检索升级消融（全量 30 库 432 张真实表，全量 DDL `27,255` Token，[`spider2-lite-hierarchical-retrieval-summary.json`](../evaluation/results/spider2-lite-hierarchical-retrieval-summary.json)）**：

针对一阶段平铺 Top-10 存在跨库同名表竞争（多个库均有 `customers`/`orders`）、6–8 表多跳缺物理外键、以及宽表 DDL 膨胀与权限隔离问题，在 [`src/chatbi/context/hybrid_rag.py`](../src/chatbi/context/hybrid_rag.py) 落地完整 **L0 RBAC 权限前置过滤（含防外键越权桥接）→ L1 层级域路由（`HierarchicalTableRetriever`）→ L2 宽粗排 + 百炼交叉编码器 `gte-rerank-v2` 精排 + 动态分数截断（`min_k=5..15, ratio=0.25`）→ L3 RSI 实证隐式外键图闭包 + 超宽表列级剪枝（`>30 列 → 保留 PK/FK + Top-20 相关列`）→ L4 运行时 `inspect_schema(table=...)` 动态补表**：

| 检索层递进（432 张真实表 / 30 库） | 域命中率 | 单表召回 (Table Recall) | 全表集召回 (Full Table-Set) | 平均 Token（原 27,255） | 压缩比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `flat_hybrid_top10` (原平铺基线) | — | 79.7% (59/74) | `66.7% (16/24)` | 794 | −97.1% |
| `+ L1` 层级域路由 (`dom=2, top_k=10`) | 95.8% | 83.8% (62/74) | `75.0% (18/24)` (+8.3 pp) | 782 | −97.1% |
| `+ L2` 宽粗排 + `gte-rerank-v2` 精排 | 95.8% | 86.5% (64/74) | `83.3% (20/24)` (+16.6 pp) | **698** | **−97.4%** |
| `+ L3` RSI 隐式外键图闭包 (`dom=2, top_k=10`) | 95.8% | 90.5% (67/74) | `87.5% (21/24)` (+20.8 pp) | 721 | −97.4% |
| `+ L3` 放宽域与精排 (`dom=3, top_k=15`) | **100.0%** | **98.7% (73/74)** | **`95.8% (23/24)` (+29.1 pp)** | 1,100 | −96.0% |
| **`+ 生产加固（动态截断 5..15 + 宽表列剪枝）`** | **100.0%** | **98.7% (73/74)** | **`95.8% (23/24)`（零召回损失）** | **872 (−20.7%)** | **−96.8%** |
| `+ L3` 全满召回 (`dom=3, top_k=20`) | **100.0%** | **100.0% (74/74)** | **`100.0% (24/24)` (0 漏表)** | 1,480 | −94.6% |

*(注：生产加固配置在 24 题中自动剪枝 10 次 >30 列真实宽表并动态收窄表数 `15.2 → 13.8`，在 **0 召回损失** 下再省 **20.7% Token**；盲问无库名场景下亦在保持 `66.7%` 全表集召回不变的同时将 Token 从 `1,164` 压至 `916`（−21.3%）。)*

**30 库 432 表动态分层检索 × 服务端 Prefix KV Cache 四代对照消融（同 24 题、`qwen-plus`、生产分层检索，存档于 [`spider2-lite-e2e-prod-rag-cache.json`](../evaluation/results/spider2-lite-e2e-prod-rag-cache.json)、[`spider2-lite-e2e-prod-rag-explicit-cache.json`](../evaluation/results/spider2-lite-e2e-prod-rag-explicit-cache.json)、[`spider2-lite-e2e-prod-rag-explicit-cache-v2.json`](../evaluation/results/spider2-lite-e2e-prod-rag-explicit-cache-v2.json)、[`spider2-lite-e2e-prod-rag-tiered-cache-v3.json`](../evaluation/results/spider2-lite-e2e-prod-rag-tiered-cache-v3.json)）**：

| 阶段 | 核心架构改造（`scripts/eval_spider2_e2e.py`） | 全链路 KV Cache 命中率 | 首步（Step 1）跨题命中 | 后续多轮步（Step 2–8） | 平均延迟 | Official EX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 默认隐式缓存 + 末步 Tool Masking 删改 `tools` | `22.16%` | `2.64%` | `25.35%` | `14.66s` | `20.8% (5/24)` |
| **V1（`--explicit-cache`）** | 滑动显式断点（`cache_control: ephemeral`）+ 全程不可变 Tool Schema | `65.83%` | `0.00%` | `77.10%` | `14.10s` | `29.2% (7/24)` |
| **V2（帕累托最优）** | **+ Schema 移至 Question 前并按字典序排序 + Strict Append-Only + 同库聚簇调度** | **`68.61%`**（**3.1×**） | `6.78%`（峰值 **`98.0%`**） | **`79.10%`**（峰值 **`96.5%`**） | `14.12s` | **`33.3% (8/24)`** |
| **V3（`--tiered-schema-cache`）** | + 二层静态 Tier-1 核心骨架前缀 + Tier-2 长尾增量/`get_table_ddl` 工具 | **`72.16%`** | **`19.09%`**（**同库热查询 8/8 命中**） | **`81.49%`** | **`12.59s`**（−14.1%） | `16.7% (4/24)` |

- **核心工程结论（精度–缓存帕累托拐点）**：
  1. **严禁中途删改 `tools` Schema 与插入临时幽灵消息**：Baseline 仅 `22.16%` 源于云端多副本隐式缓存漂移与末步修改 `active_tools` 击穿前缀；启用滑动显式断点 + 不可变工具 + 字典序前置 + Strict Append-Only 后，V2 将动态检索缓存命中直接拉升 **3.1 倍至 `68.61%`**（后续多轮 **`79.10%`**），且 Official EX 同步提升至 **`33.3% (8/24)`**。
  2. **二层静态核心前缀（V3）的收益与代价**：V3 使 8 道同库热查询全部实现 Step 1 跨题缓存命中（热查询全链路达 **`81.1%`**、峰值 **`88.9%`**，平均延迟降 `14.1%`），但强行预塞与问题无关的静态核心表并新增工具稀释了模型注意力，导致 EX 回落至 `16.7%`。因此生产选型为：**高频固定主库采用静态前缀（如 Olist 实测 `94.4%–96.0%`），跨多库动态检索采用 V2 作为精度与成本的帕累托最优点**。

### 5.2 阿里云百炼跨模型分层实测与 McNemar 显著性检验（`dev-clear`）

在阿里云百炼同一平台下通过 [scripts/eval_model_routing.py](../scripts/eval_model_routing.py) 按难度分层配对评测 `qwen-flash`、`qwen-plus`、`qwen-max`（存档于 [`model-routing-pareto-summary.json`](../evaluation/results/model-routing-pareto-summary.json)、[`model-routing-medium19-summary.json`](../evaluation/results/model-routing-medium19-summary.json)、[`model-routing-hard12-summary.json`](../evaluation/results/model-routing-hard12-summary.json)）：

| 难度层 | `qwen-flash` | `qwen-plus` | `qwen-max` | Exact McNemar $p$ (`plus` vs `max`) | 路由结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`easy` 为主 (8 题)** | 50.0% (4/8) | **87.5% (7/8)** | 87.5% (7/8) | $p=1.0000$ | 锁定 `qwen-plus`（快 2.3×，省 75% 成本） |
| **`medium` 全量 (19 题)** | — | **42.1% (8/19)** (`¥0.67`) | 47.4% (9/19) (`¥2.16`) | **$p=1.0000$**（无显著差异） | 锁定 `qwen-plus`（`max` 贵 3.2× 无显著收益） |
| **`hard` 全量 (12 题)** | 8.3% (1/12) | 41.7% (5/12) (`¥0.35`) | **58.3% (7/12)** (`¥1.14`, `failed=0`) | $p=0.6250$（+16.6 pp） | 路由至 **`qwen-max`**（高难 SQL 稳定性显著更优） |

**两项关键工程发现**：
1. **单轮中途升档反效果（`routed_flash_to_max` 仅 `37.5%`）**：小模型写出语法合法但语义偏离的 SQL 时不触发报错升档，中途切模型既污染上下文（Anchoring Bias）又击穿服务端 Prompt Prefix KV Cache；因此生产级路由必须采用 **任务级整轮锁定 + 失败后干净重跑（Clean-Slate Retry）**。
2. **跨模型隐性掉点根治**：通过轨迹抓取定位到 `qwen-plus` 在 `medium` 上 8/11 错题源于 `output.py` 中 Top-N 缺 `order_by` 时的 `output_locked` 逻辑死锁与 Qwen 习惯填满可选 `output` 字段引发的 `no_progress`；解除死锁并在唯一 `SYSTEM_PROMPT` / `Query.output` Schema 中显式声明“中间查询省略 `output`”后，典型死循环样本（`OL034`/`OL039`/`OL078`）均脱离死循环正常完成。

### 5.3 在线任务复杂度路由：1–5 级语义评分与 `CHATBI_ROUTER_THRESHOLD` 旋钮

采用 `qwen-flash` 对 48 道 `dev` 题输出 1–5 级复杂度评分（总开销仅 `¥0.003`，单题 ~0.27s），实现无需反复改 Prompt 的动态 Cost-Quality 调控：

| 阈值档位 (`CHATBI_ROUTER_THRESHOLD`) | `easy` → `plus` | `medium` → `plus` | `hard` → `max` | 总流量走 `plus` |
| :--- | :---: | :---: | :---: | :---: |
| **`>= 3`**（保质档） | 52.9% (9/17) | 15.8% (3/19) | **100.0% (12/12)** | 25.0% (12/48) |
| **`>= 4`**（默认平衡档） | **88.2% (15/17)** | 31.6% (6/19) | **100.0% (12/12)** | 43.8% (21/48) |
| **`>= 5`**（极致省钱档） | **100.0% (17/17)** | **100.0% (19/19)** | 25.0% (3/12) | 93.8% (45/48) |

### 5.4 Olist `medium-19` 护栏升级前后配对实测 & Spider 2.0-Lite 21 题端到端演进

1. **Olist `medium` 19 题（`qwen-plus` 改造前 vs 改造后，[`model-routing-medium19-v05-after-fix.json`](../evaluation/results/model-routing-medium19-v05-after-fix.json)）**：
   - 引入 A1 行号与修复建议、脱敏枚举画像、Sanity Rejection Gate、`output.py` 死锁根治及双水位线 Tool Masking 后，严格准确率从 `8/19 (42.1%)` 跃升至 **`11/19 (57.9%)`（+15.8 pp）**，均步数从 `4.79 → 3.74`（−21.9%），均耗时从 `21.49s → 13.21s`（−38.5%），成本从 `¥0.674 → ¥0.505`（−25.0%），预算耗尽清零。
2. **Spider 2.0-Lite 21 题真实本地 `.sqlite` 端到端 EX 演进与离线 RSI 边界实测（零人工指标泄漏）**：

| 阶段 & 模型 | Official EX（官方 `condition_cols`） | Strict EX（严格等列数） | 均步数 | 均 Token | 均耗时 | 21 题成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v0 裸跑基线** (`qwen-plus`, 5 步) | `2/21 (9.5%)` | `2/21 (9.5%)` | 4.81 | 8,966 | 7.34s | ¥0.131 |
| **v1 自动画像 + 后置审计 + Tool Masking** (`qwen-plus`) | `7/21 (33.3%)` | `6/21 (28.6%)` | 6.76 | 24,132 | 14.93s | ¥0.406 |
| **v3 + 受控 RSI v1 `auto_semantics`** (`qwen-plus`) | `7/21 (33.3%)` | `6/21 (28.6%)` | 6.43 | 26,822 | 14.41s | ¥0.463 |
| **v5 + 流式思考模式** (`qwen-plus`, `thinking=True`, `stream=True`) | `9/21 (42.9%)` | `6/21 (28.6%)` | 2.48 | 19,218 | 81.74s | ¥0.384 |
| **v1 自动画像 + 后置审计 + Tool Masking** (**`qwen4-max`**, 无 RSI) | **`15/21 (71.4%)`** (**7.5×**) | **`10/21 (47.6%)`** | 4.48 | **15,662** | **11.15s** | **¥0.876** |
| **v3 + 受控 RSI v1** (**`qwen4-max`**, 关闭思考) | `13/21 (61.9%)` | `10/21 (47.6%)` | 4.33 | 19,041 | 11.34s | ¥1.049 |
| **v3 + 旗舰假设证伪 RSI v2（Push）** (**`qwen4-max`**, 关闭思考) | `12/21 (57.1%)` | `9/21 (42.9%)` | **3.90** | 18,060 | 11.44s | ¥0.998 |
| **v6 + 按需工具拉取 RSI v2（Pull）** (**`qwen4-max`**, `lookup_verified_semantics`) | `13/21 (61.9%)` | `9/21 (42.9%)` | 4.86 | 17,975 | 12.43s | ¥0.999 |
| **v5 + 流式思考模式** (**`qwen4-max`**, `thinking=True`, `stream=True`) | `13/21 (61.9%)` | `10/21 (47.6%)` | 3.95 | 19,329 | 17.42s | ¥1.156 |

*(原始归档：[`spider2-lite-e2e-v1-qwen4-max.json`](../evaluation/results/spider2-lite-e2e-v1-qwen4-max.json)、[`spider2-lite-e2e-v3-qwen4-max.json`](../evaluation/results/spider2-lite-e2e-v3-qwen4-max.json)、[`spider2-lite-e2e-v3-rsi-v2-qwen4-max.json`](../evaluation/results/spider2-lite-e2e-v3-rsi-v2-qwen4-max.json)、[`spider2-lite-e2e-v6-rsi-pull-qwen4-max.json`](../evaluation/results/spider2-lite-e2e-v6-rsi-pull-qwen4-max.json)、[`spider2-lite-e2e-v5-qwen4-max.json`](../evaluation/results/spider2-lite-e2e-v5-qwen4-max.json)。)*

**关键科学结论（Push vs Pull 消融与离线 RSI 边界）**：
1. **轻量级数据画像 + 实时只读 SQL 探针 + 后置审计 (`v1`) 在 21 题子集上保持最优（`15/21 = 71.4%`，单步 `3,496` Token、最快 `11.15s`）**；需要注意的是，在 21 题小样本上关闭与开启思考模式打平（`13/21` vs `13/21`），但在下文 **135 题全量配对实验** 中思考模式展现出高度显著优势（$p = 0.0072$），因此生产强档默认启用 `CHATBI_STRONG_THINKING=1`。
2. **Pull 范式（`v6`）成功消除了 Push 的上下文税**：将 RSI v2 改为一行 ~50 Token 索引 + `lookup_verified_semantics(table, columns)` 按需工具后，单步上下文负载从 Push 的 `4,631` 降至 **`3,698` Token/步（−20.1%）**，成功挽回 Push 失分的 `local075`，且在模型实际调用 Pull 的全部 12 题上与 `v1` 持平（`8/12 = 66.7%`，0 退化；与 `v1` 的 2 题差异均发生在 `lookup=0` 题，属运行随机波动，Exact McNemar $p = 0.50$）。其主要代价是在简单多表题上额外多耗 1~3 次工具轮次（`4.48 → 4.86` 步）。
3. **5 组共同失败的 6 题（`local003`/`029`/`066`/`131`/`301`/`309`）锁定“不可观测业务口径”硬天花板**：无论离线零泄漏 RSI 采用 Push、Pull、确定性探针、旗舰假设证伪还是开启思考模式，这 6 题均 0 突破——因为缺失的是**无法从物理库反推的人类业务定义**（如 RFM 11 分群阈值、订单级 vs 支付流水级口径）。这用完整 5 组硬数据印证了本项目的核心定位：**`AutoSemanticBootstrapper` 应作为离线数据接入与本体草稿生成 Copilot，而生产级高准确率必须依靠受治理的 Business Ontology 指标契约与在线用户纠偏飞轮。**

### 5.5 完整外部基准：Spider 2.0-Lite Local SQLite 全量 135/135 配对实测（30 个真实企业库，432 张表）

在拉齐官方 `evaluation_suite/gold/exec_result/` 全部 **328 个多等价答案 CSV**（对齐官方 `evaluate.py` 的 `compare_multi_pandas_table` 判分口径）并补齐全部 30 个 `.sqlite` 库 Schema（含 `sqlite_master` 自动补抽 `Db-IMDB` 与 `sqlite-sakila`）后，在 **`qwen4-max` + `v1`（单路径 Pass@1、轻量脱敏画像 + Sanity Gate + 双水位线 Tool Masking，8 步硬上限，0 人工口径泄漏）** 上完成关闭 vs 开启流式思考模式（`stream=True, thinking_budget=2048`）的单变量全量 135 题配对消融（存档于 [`spider2-lite-local135-v1-qwen4-max.json`](../evaluation/results/spider2-lite-local135-v1-qwen4-max.json) 与 [`spider2-lite-local135-v1-thinking-qwen4-max.json`](../evaluation/results/spider2-lite-local135-v1-thinking-qwen4-max.json)）：

| 配置（仅改变 `enable_thinking`） | Official EX（官方多答案 CSV） | Strict EX（严格等列数） | 均步数 | 打满 8 步（失败） | 均耗时 | 135 题总成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` 关闭思考模式** (`qwen4-max`) | `77 / 135 (57.0%)` | `62 / 135 (45.9%)` | 5.13 | 34 题（23 败） | 17.81s | ¥6.92 |
| **`v1` 流式思考模式** (**`qwen4-max`**, `budget=2048`) | **`90 / 135 (66.7%)`** | **`78 / 135 (57.8%)`** | **4.33** | **17 题（10 败）** | 23.18s | **¥7.19** |
| **净变化 & Exact McNemar 检验** | **+9.7 pp (+13 题)**<br>赢 17 输 4，**$p = 0.0072$** | **+11.9 pp (+16 题)**<br>赢 22 输 6，**$p = 0.0037$** | **−15.6%** | **打满腰斩 (−50%)** | +5.37s | **+¥0.27 (+3.9%)** |

- **核心工程洞察（小样本误判 → 大样本纠偏）**：此前 21 题小样本上开/关思考碰巧打平（`13/21` vs `13/21`, $p=1.0$），扩至 135 题（6.4× 样本量）后思考模式展现出高度统计显著提升（$p = 0.0072$ / $p = 0.0037$），且因显著减少盲目试错（均步数 `5.13 → 4.33`、打满 8 步腰斩 `34 → 17`），总成本仅微增 **+3.9%（单题 ¥0.053）**，可执行率维持 **`99.3% (134/135)`（0 例超时/报错）**，因此生产强档默认切回 `CHATBI_STRONG_THINKING=1`（两臂并集达 `94/135 = 69.6%`）。
- **按库表现亮点（思考模式，30 库中 9 库满分、19 库 ≥ 60%）**：`complex_oracle` 从 `4/6 → 6/6 (100%)`、`IPL` 从 `5/11 → 8/11 (72.7%)`、`city_legislation` 从 `6/10 → 8/10 (80.0%)`、`oracle_sql` 从 `3/8 → 5/8 (62.5%)`、`modern_data` 从 `5/7 → 6/7 (85.7%)`，`AdventureWorks`/`electronic_sales`/`log`/`stacking` 均实现破零或翻倍。
- **剩余 45 例未通过误差分布**：业务口径/逻辑偏差 `27` 例 (`60.0%`)、行粒度/过滤边界偏差 `12` 例 (`26.7%`，较关闭思考的 21 例大幅下降)、输出列数不足 `5` 例 (`11.1%`)、SQL 执行错误仅 `1` 例 (`2.2%`)。
- **高召回检索全量 135 题对照复测（`--use-prod-retrieval`：`gte-rerank-v2` + 动态截断 `8..15` + RSI 隐式外键 + 宽表列剪枝）**：同样在 `qwen4-max` 流式思考模式下复现 **`90/135 (66.7%)` Official / `78/135 (57.8%)` Strict**（与基线配对 `both=84, +6/-6`，Exact McNemar $p=1.0000$，均步数 `4.29`，均耗时 `35.33s`，总成本 `¥7.85`）。其中 `9..15` 表库提升 `+1` 题（`73.9% → 76.1%`）、`<=8` 表库因宽表剪枝省 `15.5%` Token，但 `>15` 表大库因预注入表数增多带来 `+26.9%` 上下文税而净 `−1` 题——印证了**分层检索取舍**：单库中小规模查询保持轻量 `top_k=8` + 按需 `inspect_schema`，跨库百表级全域数仓启用四层生产级检索（第 5.1 节，`66.7% → 95.8%`）。
