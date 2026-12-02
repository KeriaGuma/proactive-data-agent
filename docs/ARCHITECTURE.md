# 架构设计与关键工程取舍

## 1. 为什么采用“两级主动看护 + 自适应双速编排”，而非单一 ReAct 大循环？

在早期实验（Round 2，384 案例配对对照）与企业生产成本测算中，我们发现两个关键规律：
1. **高频监控不能烧大模型 Token**：企业每天有数十条核心经营监控规则，若每次巡检都拉起多轮 ReAct Agent，不仅 Token 账单高昂，还会在上游数仓延迟（月底缺天）或已知大促回调（如黑五次月自然回落）时产生严重的**告警疲劳（Alert Fatigue）**。
2. **单轮确定性问数与多步异动归因需要不同执行范式**：单轮标准问数走编译快路径延迟最低、零扇出错误；而面对**跨期异动归因**（如“7 月相比 8 月 GMV 为什么下跌？”），固定工作流只能平铺一阶维度（二阶交叉根因召回率为 `0%`），必须由自主 Agent 根据一阶数据信号动态挑选头部异动项向正交维度做 `depth=2` 子集下钻。

因此系统设计为四级闭环架构（v0.4）：
- **L1 常驻动态感知与暗雷扫描（`ProactiveSentinel` + `watermark.py`，0 LLM 调用）**：自动锚定数仓最新分区水位计算滚动窗口与历史 **Z-Score**，先过 **数据完整性门控** 与 **四层业务本体事件日历降噪**；即使大盘总体平稳，仍通过 **Subspace Spotlight** 主动检出被反向波动抵消掩盖的区域/品类暴跌暗雷。
- **L1.5 跨指标与非结构化融合深度研究（`ProactiveDeepResearcher`）**：对高优异动按 Plan+ReAct 横向联立核查 `orders`/`aov`/`on_time_rate`/`avg_review`/`cancel_rate`，并在服务端对低分评论做**隐私安全脱敏主题统计（零单条 PII 暴露）** + 经营规则手册 RAG 对齐，产出根因结论与行动建议。
- **常态化经营洞察报告与飞书双向协同（`ExecutiveBriefingEngine` + `FeishuBotService`）**：支持定时/按需订阅北极星经营报告并切换 **「仅管理层结论」与「含 AI 推理轨迹及 AST RLS SQL」** 双分享粒度；支持飞书交互卡片按钮原地回调、沿告警消息串（Thread）继承租户 RLS 上下文追问及本地 WebSocket 长连接接入。
- **L2 双速交互编排（`AdaptiveOrchestrator` / `InvestigationRuntime`）**：面向探索式问数与多轮可证伪假设下钻，支持从主动告警一键携带 `AnalysisGoal` 接力深潜。

---

## 2. 双路混合检索（Hybrid RAG）与外键最短路径闭包

当企业数仓扩展到数十张表与多份非结构化制度文档时，全量拼接 Schema 会迅速撑爆上下文并干扰列选择；而纯向量检索容易漏掉精确物理列名（如 `shipping_limit_date`），纯词法 BM25 又难以覆盖口语别名。`HybridRetriever` 采用三层设计：

1. **BM25 + 向量双路 RRF 融合**：中英混合分词（自动切分 `snake_case` 标识符与中文双字词组）的 Okapi BM25 负责精确词法匹配；向量通道支持接入 OpenAI 兼容 `/embeddings` 稠密向量服务（带 SQLite SHA-256 内容寻址缓存），并提供**零领域硬编码的子词 N-Gram 特征哈希（`FeatureHashEmbedder`）+ 声明式 YAML 同义词投影**作为离线零依赖兜底，经 $\text{RRF}(d) = \sum_{r} \frac{1}{60 + \text{rank}_r(d)}$ 融合排序。
2. **多源外键最短路径闭包（`expand_fk_closure`）**：当检索仅召回 `order_items` 与 `customers` 时，在 `schema_graph` 无向图上对所有已召回实体对计算 BFS 最短路径，自动补齐桥接主表 `orders`（同时过滤无外键孤立表干扰），将检索集全表完整召回率从纯 BM25 的 `50.0%` 提升至 `75.0%`、连通可连接率提升至 `75.0%+`。
3. **标题感知 Markdown 切片与防投毒样本飞轮**：保留代码块完整性并记录 `doc_id#Lstart-Lend` 行级溯源与 SHA-256；用户提交的纠错 SQL 必须先过 `readonly_sql` 静态校验，且非管理员角色默认进入 `pending_review` 队列，经管理员审核后才索引入全局 Few-shot 库，防止跨租户口径污染与 Prompt 注入。

---

## 3. 声明式 `sqlglot` 语法树护栏与红队绕过防御

不依赖脆弱的正则黑名单，所有安全与语义约束均在 `sqlglot` AST 上静态完成：

- **消除 Chasm Trap 1:N 乘法放大（`sql_ast.py`）**：递归扫描所有 CTE、子查询与外层 `SELECT`，根据 `schema_graph` 中的 `one_to_many_fact` 与 `parent_key` 判断某作用域是否直接连接了 $\ge 2$ 张未按父主键预聚合的 `1:N` 事实表（如 `order_items` + `order_payments`）；严格区分普通 `SELECT DISTINCT *`（仍为明细粒度）与 `GROUP BY order_id` / `DISTINCT ON (order_id)`（已收敛至父实体粒度），在查库前拦截乘法失真并给出修复提示。
- **零拷贝多租户 AST 行级隔离（RLS）及遮蔽防御（`database.py`）**：将受保护物理表自动重写为 `__rls_<table>` 过滤视图；**显式拦截定义与物理底表同名的用户 CTE（如 `WITH orders AS (SELECT * FROM orders)`）及保留前缀 `__rls_`**，彻底封堵同名作用域遮蔽绕过。
- **列级 PII 脱敏（Column RBAC）及结构体投影防御**：对非全局角色，除拦截显式敏感列（邮编/城市/评论正文）与受保护表 `SELECT *` 外，还**静态阻断 DuckDB 整行结构体引用（如 `SELECT c FROM customers c`）、`TABLE customers` 简写及动态 `COLUMNS('.*')` 通配表达式**，并为无聚合明细查询自动注入 `LIMIT 1000`。
- **分析产物与交付契约解耦（`output.py` / `tools.py`）**：大表完整存入 SQLite WAL Artifact 库（向 LLM 仅返回轻量预览与引用 ID），交付层按查询前锁定的 `OutputPlan` 做确定性列投影，拒绝在已被错误 `LIMIT` 截断的子集上二次重排；当查询 SQL 附带订单量、分母等核验辅助列时，系统自动将其剥离至 `supporting_evidence` 折叠面板，保证主交付表契约严格对齐且不丢失业务核对证据。

---

## 4. 认证边界、双层缓存（KV Prefix + Execution Memoization）与可执行技能

- **认证与 Web 安全边界（`auth.py` / `app.py`）**：内置常量时间 `scrypt` 密码校验与 HMAC-SHA256 会话令牌（支持 `CHATBI_STRICT_AUTH=1` 强制鉴权模式，禁用明文请求头伪造身份），全站启用严格 `Content-Security-Policy` 并对前端渲染做全量 HTML 转义。
- **推理层静态前缀 KV 缓存（`cached_planned`）**：将去重紧凑化表结构、全局业务规则与固定工具 Schema 锁定在消息序列最前端，将问题相关的动态 Hybrid RAG 证据块后置，并在高步数（$\ge 6$ 步）时仅折叠中段历史保留静态头部。在 `dev` 全量 96 案例实测中，服务端 Prompt Cache 命中率达 **`94.4%–96.0%`**，将 `dev-clear` 准确率推升至 **`100.0%（48/48，p=0.031）`** 的同时使等效计费 Token 再降 **`58.1%–74.9%`**。
- **执行层确定性 Memoization（`ExecutionCache`）**：早期实验显示让 LLM 主动传参复用历史结果的命中率为 `0%`。现将缓存下沉至工具执行层，按 `(normalized_plan_or_ast, semantic_hash, data_identity, tenant_scope)` 自动命中，数据文件或租户权限变化时自动失效。
- **零模型技能重放（`skills.py`）**：将验证通过的问数或二阶归因路径抽取为参数化 Skill 蓝图，跨周/跨月复盘时 **0 次模型调用** 确定性重算，同时实时套用调用者本人的 AST RLS 与 Column RBAC 权限。

---

## 5. v0.5 生产级工程化升级：可靠性、生态标准化与不确定性边界

1. **Per-Step Checkpoint、工具幂等、断连取消与可观测性（`storage.py` / `runtime.py` / `observability.py`）**：
   - SQLite WAL 新增 `run_checkpoints`、`tool_idempotency` 与 `trace_spans` 表：每步推理与工具执行后原子落盘检查点，支持中断/崩溃/取消后的无损断点续传（`POST /api/v1/chat/resume`），查询类工具按 `(run_id, step, tool_name, args_hash)` 幂等防重跑。
   - SSE 流监听客户端断连（`request.is_disconnected()`）实时触发 `cancel_event` 中止上游推理，并通过 `request_id` 幂等重放防止页面刷新重复计费；内置零依赖 OpenTelemetry 兼容 Span 追踪与 Prometheus 指标端点（`GET /api/v1/metrics`）。
2. **版本化 `ModelCapabilityCatalog`、任务级三层路由与标准 MCP Server（`model_router.py` / `router.py` / `mcp_server.py`）**：
   - 基于 `assets/semantics/model_catalog.yaml` 与 Pydantic **判别联合（Discriminated Union）** 在网络调用前本地拦截模型不兼容参数，并内置熔断器（`CircuitBreaker`）自动降级 Fallback。
   - **任务级在线复杂度路由（严禁单轮中途切模型以保护 KV Cache 与防锚定污染）**：
     - **Layer-1（0 Token 结构短路）**：对 `deep_investigation`、跨源融合及多 `1:N` 事实表风险直接升档强模型；
     - **Layer-2（冷启动语义评分）**：采用轻量模型（如 `qwen-flash`）输出 1–5 级复杂度评分，配合 `CHATBI_ROUTER_THRESHOLD`（默认 `4`）实现零标注数据下的 Cost-Quality 动态分流；
     - **Layer-3（整轮干净重跑兜底）**：若 `standard` 路径最终 `FAILED/EXHAUSTED`，清空污染上下文后用强模型从 Step 0 干净重跑。
   - **生产规模化演进路线（预留，待线上真实日志积累后启用）**：针对离散 1–5 分易出现“量表压缩”（如 `medium/hard` 集中落入 4 分桶）的问题，后续积累足够线上成对日志（`plus_pass` vs `max_pass`）后，将基于既有稠密 Embedding（`text-embedding-v3`）训练输出连续概率 $p \in [0, 1]$ 的轻量逻辑回归 / RouteLLM 风格分类器（或微调 ONNX DeBERTa 部署至网关），将路由目标从“人工主观难度”切换为直接预测强弱模型胜率增益 $P(\text{strong赢且weak输} \mid q)$，实现毫秒级连续阈值调控。
   - 提供标准 JSON-RPC 2.0 **MCP Server**（支持 `POST /api/v1/mcp` 与 stdio 传输），暴露 `query_semantic_metric`、`execute_readonly_sql`、`search_business_knowledge`、`run_proactive_scan` 四个工具及语义/本体资源，且**全链路继承 AST Chasm Trap 与多租户 RLS/RBAC 护栏**。
3. **三态不确定性门控与百表级扩展性实证（`ambiguity.py` / `scripts/eval_schema_scaling.py`）**：
   - 升级 `QuerySlotProfile` 评估器将用户请求明确划分为 `ready / ambiguous / out_of_domain` 三态：对超出数仓覆盖边界的域外概念（如毛利率、广告 ROI、库存周转等）在 **0 LLM Token** 下按 Grounding 原则直接拒答并推荐最相近可查指标。
   - 在注入 200 张企业干扰表（总计 209 张表）的压测中，全量 Schema 提示词膨胀至 `18,224` Token，而 `Hybrid RAG + 外键图闭包` 恒定维持 **`935` Token（−94.9%）** 且表集合召回率（`75.0%`）与指标 Recall@4（`100.0%`）零衰减。
