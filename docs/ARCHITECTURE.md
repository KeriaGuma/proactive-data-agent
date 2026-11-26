# 架构设计与关键工程取舍

## 1. 为什么手写 Agent Runtime 并保留 Workflow 对照？

在早期实验（Round 2，384 案例配对对照）中，我们观察到一个反直觉现象：在单轮标准问数任务上，固定五节点 `WorkflowRuntime`（`detect -> ask -> generate -> check -> finalize`）不仅 Token 开销更低，准确率也高于无约束的自主 ReAct 循环。但面对**跨期经营异动归因**（如“6 月相比 7 月商品金额为什么变化？”）时，固定工作流只能机械扫描所有一维分组，无法根据数据信号对头部异动类目继续向正交维度（如 `category -> seller_state`）做二阶下钻。

因此，系统采用 **自适应双速编排（`AdaptiveOrchestrator`）**：
- **Fast Path**：面向确定性指标与两期对比，优先经语义编译器（`Catalog.compile` / `compile_comparison`）一次生成无扇出风险的 SQL，结合状态驱动歧义门控，兼顾低延迟与高准确率。
- **Deep Investigation Path（`InvestigationRuntime`）**：面向异动归因，提供受控分析动作空间（两因素对称分解 `analyze_overview` -> 可证伪假设登记 `register_hypothesis` -> 正交子集下钻 `analyze_dimension` -> 假设验证 `test_hypothesis`），并基于实时 `prompt_tokens` 动态预留收尾预算，防止上下文膨胀导致半途超时。

## 2. Hybrid RAG（BM25 + Embedding + RRF）与外键图闭包

全量拼接数仓 Schema 在表规模增长时会迅速撑爆上下文并干扰列选择，而纯稠密向量检索容易漏掉精确的英文物理列名（如 `customer_unique_id`）。`HybridRetriever` 采用三层机制：
1. **双路召回 + RRF 融合**：中英混合分词 Okapi BM25 负责精确词法匹配，稠密向量（支持 OpenAI 兼容 `/embeddings` 接口及 SQLite SHA-256 持久化缓存）负责语义泛化，通过 $\text{RRF}(d) = \sum_{r} \frac{1}{60 + \text{rank}_r(d)}$ 无参数融合。
2. **外键最短路径闭包（`expand_fk_closure`）**：当召回 `order_items` 与 `customers` 时，自动沿 `schema_graph` 补全桥接主表 `orders`，避免生成断链 SQL。
3. **标题感知 Markdown 切片**：保留代码块完整性并记录 `doc_id#Lstart-Lend` 与文件 SHA-256，确保跨源业务规则有据可查。

## 3. 声明式 `sqlglot` 语法树护栏与交付契约解耦

- **消除 Chasm Trap 乘法放大（`sql_ast.py`）**：解析完整语法树（含嵌套 CTE 与子查询），识别同一 `SELECT` 作用域是否直接连接了 $\ge 2$ 张未按父实体主键预聚合的 `1:N` 事实表（如 `order_items` 与 `order_payments`），若存在 `SUM`/`AVG`/`COUNT` 聚合则在查库前直接拦截并返回修复指引。
- **分析产物与交付契约解耦（`output.py`）**：对失败案例的反事实审计表明，超过一半的早期错误并非数值算错，而是附加了辅助列、列别名不匹配或在 `LIMIT` 截断子集上重排。`OutputPlan` 在查询前锁定用户列名、排序与 Top N，在完整 Artifact 上做确定性投影与截断安全校验。

## 4. 零拷贝 AST 行/列权限隔离（RLS + Column RBAC）、确定性缓存与技能飞轮

- **AST 级行/列权限与明细熔断（`database.py`）**：无需按部门物理复制多份 `.duckdb` 数据库文件。执行层基于 `sqlglot` 将受保护基表重写为带租户过滤谓词的隔离 CTE 视图（`inject_tenant_rls`），在语法树层拦截受限角色对 `restricted_columns`（邮编/城市/评论正文等）的访问与 `SELECT *`（`enforce_column_rbac`），并为无聚合明细查询自动注入 `LIMIT 1000`（`enforce_detail_limit`）。
- **执行层确定性 Memoization（`ExecutionCache`）**：早期实验表明让 LLM 手动传参申请缓存复用的主动命中率为 0%。现将缓存下沉至工具执行层，按 `(normalized_plan_or_ast, semantic_hash, data_identity, tenant_scope)` 自动哈希命中，底层快照或权限变更时自动失效。
- **可执行分析技能固化（`skills.py`）与 Badcase Few-shot 飞轮（`hybrid_rag.py`）**：用户可将已验证的问数或二阶归因会话一键抽取为参数化 Skill 蓝图，后续切换时间窗时 **0 次大模型调用** 确定性重放并实时执行调用者权限校验；同时支持在前端结果卡片提交纠错 SQL，经 `readonly_sql` 校验后实时索引进 Hybrid RAG Few-shot 样本库，持续提升长尾查询准确率。
