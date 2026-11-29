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
