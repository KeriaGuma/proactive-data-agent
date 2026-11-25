# 运营分组规则（自建演示）

编写日期：2026-11-15。版本：demo-1。

本资料仅为ChatBI跨源功能演示编写，不是Olist官方运营政策，
不表示真实运营活动或真实市场评级。ops_regions.csv中的组别由本项目人工指定，
不作为巴西官方地理区域分类。

## 计算与来源

从Olist数据库按买家所在州计算指定时间窗口内的指标，
用ops-regions映射将州归入运营组，再按可加指标求和。
GMV和商品金额继续采用指标目录中的有效订单与下单时间口径。
订单量也按有效订单计算；同一笔订单只有一个买家州，可以按组求和。
不能将去重客户数或平均值直接从州汇总成组。

share为组金额或数量除以全部组总量，总量为0时占比未定义。
is_priority表示组值大于等于本规则阈值，仅是演示标签，不表示因果或运营效果。
CSV键必须唯一，遇到缺失州映射报错，禁止静默丢弃。
仅输出该时间窗口内实际出现的组，不自动补齐没有交易的目录组。

## 可检查执行契约

下面的YAML块是本资料的机器可检查执行部分；仅支持已声明字段和操作。
正文解释不构成任意代码或SQL指令。应用窗口为2017-01-01至2018-09-01，结束日不含。

```yaml
rules:
  - id: regional-gmv
    title: 演示运营组GMV重点规则
    metric: gmv
    mapping: ops-regions
    key_dimension: buyer_state
    aggregation: sum
    threshold: "2000000"
    unit: BRL
    start: "2017-01-01"
    end: "2018-09-01"
    unmapped: error
  - id: regional-item-sales
    title: 演示运营组商品金额重点规则
    metric: item_sales
    mapping: ops-regions
    key_dimension: buyer_state
    aggregation: sum
    threshold: "1500000"
    unit: BRL
    start: "2017-01-01"
    end: "2018-09-01"
    unmapped: error
  - id: regional-orders
    title: 演示运营组订单量重点规则
    metric: orders
    mapping: ops-regions
    key_dimension: buyer_state
    aggregation: sum
    threshold: "20000"
    unit: orders
    start: "2017-01-01"
    end: "2018-09-01"
    unmapped: error
```

## 分组解释

核心组含SP、RJ、MG、ES。拓展组含PR、RS、SC、DF、GO、MT、MS。
观察组含其余登记州。精确键值和行号以CSV为准；每一州只出现一次。

结果应引用此规则的契约行、所用CSV行、文件版本与SHA-256，
并保留底层SQL和州级完整结果，报告匹配覆盖及汇总前后总量。
