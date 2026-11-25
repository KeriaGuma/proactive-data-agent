# 履约与评价分析口径说明（经营分析知识库）

版本：handbook-v1

## 1. 交易金额与客单价拆解原则

在分析两个周期的交易额变化时，必须区分 **GMV（含运费）** 与 **商品销售额 item_sales（不含运费）**：
- 若分析目标为 `item_sales`，其对应的单均指标为 `不含运费单均商品额 = item_sales / 有效订单数`，不可直接套用含运费的 `aov` 进行乘法拆解。
- 当比较自然月（如 6 月 30 天 vs 7 月 31 天）时，必须同时汇报期间总量变化与日历日均金额变化，避免将日历天数差异误判为业务增长或衰退。

## 2. 跨省履约与物流时效归属

- **签收准时率（on_time_rate）**：以买家实际签收时间 `order_delivered_customer_date` 为统计时间窗，仅纳入 `order_status = 'delivered'` 的订单。
- **卖家超时发货率（late_ship_rate）**：以订单下单时间 `order_purchase_timestamp` 为统计时间窗，逐条商品明细比较 `order_delivered_carrier_date > shipping_limit_date`（同一订单不同卖家的发货期限不同，禁止按订单取 MAX 期限聚合）。

## 3. 评价去重与不可加指标约束

- 同一 `order_id` 可能存在多条评价记录，计算平均分与好差评率时必须按 `review_creation_date DESC, review_answer_timestamp DESC` 取每单最新评价。
- 去重客户数（`buyers`）、客单价（`aov`）及各类比率指标均属于**非可加指标（Non-additive Metrics）**，严禁将各州或各类目的分组值直接相加作为全盘汇总，也不可直接计算线性差额贡献率。
