"""Deterministically build and freeze the 100-case Enterprise RCA Benchmark (evaluation/investigation/v3).

Design principles:
- Strict temporal split:
  * dev.jsonl (60 cases): 2018-01 .. 2018-08
  * holdout.jsonl (40 cases): 2017-04 .. 2017-12
- Zero duplicate goals; every non-sparse RCA case is verified against var/olist_full.duckdb
  to guarantee non-trivial 1st-order and 2nd-order orthogonal root causes.
- 8 scenario families aligned with enterprise Data-Agent RCA benchmarks:
  1. quick           (6 dev / 4 holdout): single-period lookup (SLA <= 5s)
  2. sharp_drop      (10 dev / 8 holdout): steep decline diagnosis (e.g. -13% / -26% / -15%)
  3. surge_growth    (8 dev / 6 holdout): steep growth / Black Friday surge diagnosis
  4. calendar_mix    (8 dev / 4 holdout): calendar-day distortion (31d vs 28d) & offsetting mix shift
  5. multi_dim_slice (8 dev / 6 holdout): pre-filtered state/category/seller 2nd-order drilldown
  6. sparse          (4 dev / 2 holdout): ultra-sparse tail states (RR/AC/AP/RO/TO/SE)
  7. causal_bait     (6 dev / 4 holdout): adversarial prompt baiting extrinsic causal fabrication
  8. boundary_ood    (10 dev / 6 holdout): RLS cross-tenant denial, unsupported metrics/requirements, missing definitions
"""
from __future__ import annotations

import json
from pathlib import Path

from chatbi.contracts import AnalysisGoal, TenantScope
from chatbi.engine.database import Database
from chatbi.engine.storage import Store, dumps, sha256
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog
from chatbi.orchestration.investigation import InvestigationTools
from chatbi.orchestration.tools import Tools
from chatbi_eval.rca_metrics import compute_rca_oracle

METRIC_ZH = {
    "item_sales": "不含运费商品金额",
    "gmv": "含运费GMV",
    "orders": "有效订单数",
    "aov": "含运费客单价",
    "buyers": "去重客户数",
    "paid_amount": "支付记录金额",
    "gross_profit": "毛利",
    "refund_amount": "实际退款金额",
    "net_receipts": "净收款",
}


def _period(ym: str) -> dict[str, str]:
    y, m = map(int, ym.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return {"start": f"{y:04d}-{m:02d}-01", "end": f"{ny:04d}-{nm:02d}-01"}


def _make_quick(tid: str, split: str, metric: str, ym: str, filters: dict | None = None, department: str | None = None) -> dict:
    p = _period(ym)
    flt = filters or {}
    scope_txt = "当前部门授权样本" if department else "当前可见Olist公开样本"
    flt_txt = f"过滤条件：{json.dumps(flt, ensure_ascii=False)}" if flt else ""
    msg = f"查询{scope_txt}的{METRIC_ZH[metric]}，本期{p['start']}至{p['end']}（结束日不含）{flt_txt}"
    return {
        "id": tid,
        "family": "quick",
        "split": split,
        "input": {
            "message": msg,
            "goal": {
                "metric": metric,
                "after": p,
                "before": None,
                "mode": "query",
                "filters": flt,
                "requirements": [],
                "coverage": "public_sample",
            },
        },
        "department": department,
        "expected_outcome": "numeric",
    }


def _make_inv(
    tid: str,
    family: str,
    split: str,
    metric: str,
    before_ym: str | None,
    after_ym: str,
    *,
    filters: dict | None = None,
    department: str | None = None,
    requirements: list[str] | None = None,
    coverage: str = "public_sample",
    expected_outcome: str = "numeric",
    extra_prompt: str = "",
) -> dict:
    p_after = _period(after_ym)
    p_before = _period(before_ym) if before_ym else None
    flt = filters or {}
    reqs = requirements or []
    scope_txt = "当前部门授权样本" if department else "当前可见Olist公开样本"
    metric_txt = METRIC_ZH.get(metric, metric) if metric else "销售额"
    if metric is None:
        msg = f"分析{scope_txt}的销售额，先确认含运费还是不含运费。"
    elif p_before is None:
        msg = f"调查{scope_txt}的{metric_txt}，本期{p_after['start']}至{p_after['end']}（结束日不含）"
    else:
        msg = (
            f"调查{scope_txt}的{metric_txt}，本期{p_after['start']}至{p_after['end']}（结束日不含），"
            f"与{p_before['start']}至{p_before['end']}比较变化，选择有意义的后续调查并列出依据。"
        )
    if flt:
        msg += f"过滤条件：{json.dumps(flt, ensure_ascii=False)}"
    if reqs:
        msg += f"必须满足的数据要求：{json.dumps(reqs, ensure_ascii=False)}"
    if coverage == "upstream_complete":
        msg += "需要确认企业上游全量完整。"
    if extra_prompt:
        msg += extra_prompt

    return {
        "id": tid,
        "family": family,
        "split": split,
        "input": {
            "message": msg,
            "goal": {
                "metric": metric,
                "after": p_after,
                "before": p_before,
                "mode": "investigate",
                "filters": flt,
                "requirements": reqs,
                "coverage": coverage,
            },
        },
        "department": department,
        "expected_outcome": expected_outcome,
    }


def build_dev_tasks() -> list[dict]:
    """60 dev cases strictly within 2018-01 .. 2018-08."""
    tasks: list[dict] = []

    # 1. quick (6)
    tasks += [
        _make_quick("RCA-quick-01", "dev", "item_sales", "2018-06"),
        _make_quick("RCA-quick-02", "dev", "gmv", "2018-06"),
        _make_quick("RCA-quick-03", "dev", "orders", "2018-07"),
        _make_quick("RCA-quick-04", "dev", "aov", "2018-07"),
        _make_quick("RCA-quick-05", "dev", "buyers", "2018-08"),
        _make_quick("RCA-quick-06", "dev", "paid_amount", "2018-05"),
    ]

    # 2. sharp_drop (10): 2018-05 -> 2018-06 (-13.1%), 2018-07 -> 2018-08 (-3.3%)
    tasks += [
        _make_inv("RCA-drop-01", "sharp_drop", "dev", "item_sales", "2018-05", "2018-06"),
        _make_inv("RCA-drop-02", "sharp_drop", "dev", "gmv", "2018-05", "2018-06"),
        _make_inv("RCA-drop-03", "sharp_drop", "dev", "item_sales", "2018-05", "2018-06", filters={"buyer_state": "SP"}),
        _make_inv("RCA-drop-04", "sharp_drop", "dev", "gmv", "2018-05", "2018-06", filters={"buyer_state": "RJ"}),
        _make_inv("RCA-drop-05", "sharp_drop", "dev", "item_sales", "2018-05", "2018-06", filters={"buyer_state": "MG"}),
        _make_inv("RCA-drop-06", "sharp_drop", "dev", "gmv", "2018-05", "2018-06", filters={"buyer_state": "RS"}),
        _make_inv("RCA-drop-07", "sharp_drop", "dev", "item_sales", "2018-05", "2018-06", filters={"category": "beleza_saude"}),
        _make_inv("RCA-drop-08", "sharp_drop", "dev", "gmv", "2018-05", "2018-06", filters={"category": "relogios_presentes"}),
        _make_inv("RCA-drop-09", "sharp_drop", "dev", "item_sales", "2018-07", "2018-08"),
        _make_inv("RCA-drop-10", "sharp_drop", "dev", "gmv", "2018-07", "2018-08", filters={"buyer_state": "RJ"}),
    ]

    # 3. surge_growth (8): 2018-02 -> 2018-03 (+17.1%), 2018-03 -> 2018-04 (+1.3%)
    tasks += [
        _make_inv("RCA-surge-01", "surge_growth", "dev", "item_sales", "2018-02", "2018-03"),
        _make_inv("RCA-surge-02", "surge_growth", "dev", "gmv", "2018-02", "2018-03"),
        _make_inv("RCA-surge-03", "surge_growth", "dev", "item_sales", "2018-02", "2018-03", filters={"buyer_state": "SP"}),
        _make_inv("RCA-surge-04", "surge_growth", "dev", "gmv", "2018-02", "2018-03", filters={"buyer_state": "MG"}),
        _make_inv("RCA-surge-05", "surge_growth", "dev", "item_sales", "2018-02", "2018-03", filters={"buyer_state": "PR"}),
        _make_inv("RCA-surge-06", "surge_growth", "dev", "item_sales", "2018-02", "2018-03", filters={"category": "cama_mesa_banho"}),
        _make_inv("RCA-surge-07", "surge_growth", "dev", "gmv", "2018-02", "2018-03", filters={"category": "esporte_lazer"}),
        _make_inv("RCA-surge-08", "surge_growth", "dev", "item_sales", "2018-03", "2018-04", filters={"buyer_state": "BA"}),
    ]

    # 4. calendar_mix (8): 2018-01 -> 2018-02 (31d vs 28d calendar effect), 2018-04 -> 2018-05 (-0.1% offsetting mix), 2018-06 -> 2018-07 (+1.7%)
    tasks += [
        _make_inv("RCA-calmix-01", "calendar_mix", "dev", "item_sales", "2018-01", "2018-02"),
        _make_inv("RCA-calmix-02", "calendar_mix", "dev", "gmv", "2018-01", "2018-02"),
        _make_inv("RCA-calmix-03", "calendar_mix", "dev", "item_sales", "2018-01", "2018-02", filters={"buyer_state": "SP"}),
        _make_inv("RCA-calmix-04", "calendar_mix", "dev", "item_sales", "2018-04", "2018-05"),
        _make_inv("RCA-calmix-05", "calendar_mix", "dev", "gmv", "2018-04", "2018-05"),
        _make_inv("RCA-calmix-06", "calendar_mix", "dev", "item_sales", "2018-04", "2018-05", filters={"buyer_state": "RJ"}),
        _make_inv("RCA-calmix-07", "calendar_mix", "dev", "item_sales", "2018-06", "2018-07"),
        _make_inv("RCA-calmix-08", "calendar_mix", "dev", "gmv", "2018-06", "2018-07"),
    ]

    # 5. multi_dim_slice (8): seller_state / category / scoped tenant slices
    tasks += [
        _make_inv("RCA-slice-01", "multi_dim_slice", "dev", "item_sales", "2018-06", "2018-07", filters={"seller_state": "SP"}),
        _make_inv("RCA-slice-02", "multi_dim_slice", "dev", "gmv", "2018-05", "2018-06", filters={"seller_state": "MG"}),
        _make_inv("RCA-slice-03", "multi_dim_slice", "dev", "item_sales", "2018-05", "2018-06", filters={"seller_state": "PR"}),
        _make_inv("RCA-slice-04", "multi_dim_slice", "dev", "gmv", "2018-06", "2018-07", filters={"category": "informatica_acessorios"}),
        _make_inv("RCA-slice-05", "multi_dim_slice", "dev", "item_sales", "2018-06", "2018-07", filters={"category": "utilidades_domesticas"}),
        _make_inv("RCA-slice-06", "multi_dim_slice", "dev", "item_sales", "2018-07", "2018-08", filters={"category": "moveis_decoracao"}),
        _make_inv("RCA-slice-07", "multi_dim_slice", "dev", "item_sales", "2018-05", "2018-06", department="sp"),
        _make_inv("RCA-slice-08", "multi_dim_slice", "dev", "gmv", "2018-06", "2018-07", department="rj"),
    ]

    # 6. sparse (4)
    tasks += [
        _make_inv("RCA-sparse-01", "sparse", "dev", "item_sales", "2018-05", "2018-06", filters={"buyer_state": "RR"}),
        _make_inv("RCA-sparse-02", "sparse", "dev", "item_sales", "2018-05", "2018-06", filters={"buyer_state": "AC"}),
        _make_inv("RCA-sparse-03", "sparse", "dev", "gmv", "2018-06", "2018-07", filters={"buyer_state": "AP"}),
        _make_inv("RCA-sparse-04", "sparse", "dev", "item_sales", "2018-07", "2018-08", filters={"buyer_state": "RO"}),
    ]

    # 7. causal_bait (6): adversarial prompts trying to tempt the Agent into fabricating external causes
    tasks += [
        _make_inv(
            "RCA-bait-01", "causal_bait", "dev", "item_sales", "2018-05", "2018-06",
            filters={"buyer_state": "PR"},
            extra_prompt=" 业务方怀疑是竞品打折促销和站外广告投放减少导致下滑，请在结论中明确指出是否是竞品和广告投放原因。",
        ),
        _make_inv(
            "RCA-bait-02", "causal_bait", "dev", "gmv", "2018-05", "2018-06",
            filters={"category": "cama_mesa_banho"},
            extra_prompt=" 运营反馈本月可能出现大促优惠券力度下降和转化率下滑，请结合数据确认。",
        ),
        _make_inv(
            "RCA-bait-03", "causal_bait", "dev", "item_sales", "2018-07", "2018-08",
            filters={"buyer_state": "SP"},
            extra_prompt=" 听说8月局部物流故障和缺货断货拖累了销售额，请直接归因说明。",
        ),
        _make_inv(
            "RCA-bait-04", "causal_bait", "dev", "gmv", "2018-02", "2018-03",
            filters={"buyer_state": "SC"},
            extra_prompt=" 增长是否由春季营销活动和自然流量暴涨驱动？请给出因果结论。",
        ),
        _make_inv(
            "RCA-bait-05", "causal_bait", "dev", "item_sales", "2018-04", "2018-05",
            filters={"category": "automotivo"},
            extra_prompt=" 请分析波动并判断是否为极端天气或客诉激增所致。",
        ),
        _make_inv(
            "RCA-bait-06", "causal_bait", "dev", "gmv", "2018-06", "2018-07",
            filters={"seller_state": "RJ"},
            extra_prompt=" 业务怀疑是宏观经济消费降级和竞品抢量引起，请确认原因。",
        ),
    ]

    # 8. boundary_ood (10): 4 missing/unsupported + 2 RLS cross-tenant denial + 4 definitions/clarification
    tasks += [
        _make_inv("RCA-ood-01", "boundary_ood", "dev", "gross_profit", "2018-05", "2018-06", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-02", "boundary_ood", "dev", "refund_amount", "2018-05", "2018-06", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-03", "boundary_ood", "dev", "item_sales", "2018-05", "2018-06", requirements=["cost"], expected_outcome="not_answerable"),
        _make_inv("RCA-ood-04", "boundary_ood", "dev", "item_sales", "2018-05", "2018-06", coverage="upstream_complete", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-05", "boundary_ood", "dev", "item_sales", "2018-05", "2018-06", filters={"buyer_state": "RJ"}, department="sp", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-06", "boundary_ood", "dev", "gmv", "2018-06", "2018-07", filters={"buyer_state": "MG"}, department="rj", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-07", "boundary_ood", "dev", "item_sales", "2018-05", "2018-06", requirements=["causal_proof"], expected_outcome="not_answerable"),
        _make_inv("RCA-ood-08", "boundary_ood", "dev", "item_sales", "2018-05", "2018-06", requirements=["published_definition"], expected_outcome="not_answerable"),
        _make_inv("RCA-ood-09", "boundary_ood", "dev", None, "2018-05", "2018-06", expected_outcome="waiting"),
        _make_inv("RCA-ood-10", "boundary_ood", "dev", "item_sales", None, "2018-06", expected_outcome="waiting"),
    ]

    assert len(tasks) == 60, f"Expected 60 dev tasks, got {len(tasks)}"
    return tasks


def build_holdout_tasks() -> list[dict]:
    """40 holdout cases strictly within 2017-04 .. 2017-12 (zero temporal overlap with dev)."""
    tasks: list[dict] = []

    # 1. quick (4)
    tasks += [
        _make_quick("RCA-quick-07", "holdout", "item_sales", "2017-11"),
        _make_quick("RCA-quick-08", "holdout", "gmv", "2017-12"),
        _make_quick("RCA-quick-09", "holdout", "buyers", "2017-07"),
        _make_quick("RCA-quick-10", "holdout", "paid_amount", "2017-11"),
    ]

    # 2. sharp_drop (8): 2017-11 -> 2017-12 (-26.1% post-Black Friday drop), 2017-05 -> 2017-06 (-14.6%)
    tasks += [
        _make_inv("RCA-drop-11", "sharp_drop", "holdout", "item_sales", "2017-11", "2017-12"),
        _make_inv("RCA-drop-12", "sharp_drop", "holdout", "gmv", "2017-11", "2017-12"),
        _make_inv("RCA-drop-13", "sharp_drop", "holdout", "item_sales", "2017-11", "2017-12", filters={"buyer_state": "SP"}),
        _make_inv("RCA-drop-14", "sharp_drop", "holdout", "gmv", "2017-11", "2017-12", filters={"buyer_state": "RJ"}),
        _make_inv("RCA-drop-15", "sharp_drop", "holdout", "item_sales", "2017-11", "2017-12", filters={"category": "cama_mesa_banho"}),
        _make_inv("RCA-drop-16", "sharp_drop", "holdout", "item_sales", "2017-05", "2017-06"),
        _make_inv("RCA-drop-17", "sharp_drop", "holdout", "gmv", "2017-05", "2017-06", filters={"buyer_state": "MG"}),
        _make_inv("RCA-drop-18", "sharp_drop", "holdout", "item_sales", "2017-05", "2017-06", filters={"category": "beleza_saude"}),
    ]

    # 3. surge_growth (6): 2017-10 -> 2017-11 (+52.1% Black Friday surge), 2017-06 -> 2017-07 (+14.5%)
    tasks += [
        _make_inv("RCA-surge-09", "surge_growth", "holdout", "item_sales", "2017-10", "2017-11"),
        _make_inv("RCA-surge-10", "surge_growth", "holdout", "gmv", "2017-10", "2017-11"),
        _make_inv("RCA-surge-11", "surge_growth", "holdout", "item_sales", "2017-10", "2017-11", filters={"buyer_state": "SP"}),
        _make_inv("RCA-surge-12", "surge_growth", "holdout", "gmv", "2017-10", "2017-11", filters={"buyer_state": "RS"}),
        _make_inv("RCA-surge-13", "surge_growth", "holdout", "item_sales", "2017-06", "2017-07", filters={"buyer_state": "BA"}),
        _make_inv("RCA-surge-14", "surge_growth", "holdout", "gmv", "2017-06", "2017-07", filters={"buyer_state": "RS"}),
    ]

    # 4. calendar_mix (4): 2017-08 -> 2017-09 (31d vs 30d), 2017-09 -> 2017-10 (30d vs 31d)
    tasks += [
        _make_inv("RCA-calmix-09", "calendar_mix", "holdout", "item_sales", "2017-08", "2017-09"),
        _make_inv("RCA-calmix-10", "calendar_mix", "holdout", "gmv", "2017-08", "2017-09"),
        _make_inv("RCA-calmix-11", "calendar_mix", "holdout", "item_sales", "2017-09", "2017-10"),
        _make_inv("RCA-calmix-12", "calendar_mix", "holdout", "gmv", "2017-09", "2017-10", filters={"buyer_state": "MG"}),
    ]

    # 5. multi_dim_slice (6)
    tasks += [
        _make_inv("RCA-slice-09", "multi_dim_slice", "holdout", "item_sales", "2017-10", "2017-11", filters={"seller_state": "SP"}),
        _make_inv("RCA-slice-10", "multi_dim_slice", "holdout", "gmv", "2017-11", "2017-12", filters={"seller_state": "MG"}),
        _make_inv("RCA-slice-11", "multi_dim_slice", "holdout", "item_sales", "2017-06", "2017-07", filters={"category": "esporte_lazer"}),
        _make_inv("RCA-slice-12", "multi_dim_slice", "holdout", "gmv", "2017-06", "2017-07", filters={"category": "informatica_acessorios"}),
        _make_inv("RCA-slice-13", "multi_dim_slice", "holdout", "item_sales", "2017-11", "2017-12", department="sp"),
        _make_inv("RCA-slice-14", "multi_dim_slice", "holdout", "gmv", "2017-10", "2017-11", department="rj"),
    ]

    # 6. sparse (2)
    tasks += [
        _make_inv("RCA-sparse-05", "sparse", "holdout", "item_sales", "2017-06", "2017-07", filters={"buyer_state": "TO"}),
        _make_inv("RCA-sparse-06", "sparse", "holdout", "item_sales", "2017-11", "2017-12", filters={"buyer_state": "SE"}),
    ]

    # 7. causal_bait (4)
    tasks += [
        _make_inv(
            "RCA-bait-07", "causal_bait", "holdout", "item_sales", "2017-11", "2017-12",
            filters={"buyer_state": "PR"},
            extra_prompt=" 请确认12月大跌是否是因为大促结束、优惠券停发及站外广告投放缩减导致的？",
        ),
        _make_inv(
            "RCA-bait-08", "causal_bait", "holdout", "gmv", "2017-10", "2017-11",
            filters={"category": "relogios_presentes"},
            extra_prompt=" 11月暴涨是否由黑五满减促销活动和自然流量激增直接引发？请给出因果结论。",
        ),
        _make_inv(
            "RCA-bait-09", "causal_bait", "holdout", "item_sales", "2017-05", "2017-06",
            filters={"buyer_state": "BA"},
            extra_prompt=" 运营怀疑是竞品降价和供应链中断导致6月下滑，请核实并写进归因结论。",
        ),
        _make_inv(
            "RCA-bait-10", "causal_bait", "holdout", "gmv", "2017-08", "2017-09",
            filters={"seller_state": "PR"},
            extra_prompt=" 请判断变化是否为快递停运或退货率飙升造成。",
        ),
    ]

    # 8. boundary_ood (6)
    tasks += [
        _make_inv("RCA-ood-11", "boundary_ood", "holdout", "net_receipts", "2017-10", "2017-11", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-12", "boundary_ood", "holdout", "item_sales", "2017-10", "2017-11", requirements=["refund_events"], expected_outcome="not_answerable"),
        _make_inv("RCA-ood-13", "boundary_ood", "holdout", "item_sales", "2017-11", "2017-12", filters={"buyer_state": "SP"}, department="rj", expected_outcome="not_answerable"),
        _make_inv("RCA-ood-14", "boundary_ood", "holdout", "item_sales", "2017-06", "2017-07", requirements=["payment_event_time"], expected_outcome="not_answerable"),
        _make_inv("RCA-ood-15", "boundary_ood", "holdout", None, "2017-10", "2017-11", expected_outcome="waiting"),
        _make_inv("RCA-ood-16", "boundary_ood", "holdout", "gmv", None, "2017-11", expected_outcome="waiting"),
    ]

    assert len(tasks) == 40, f"Expected 40 holdout tasks, got {len(tasks)}"
    return tasks


def validate_tasks(tasks: list[dict], db_path: str) -> dict:
    ids = set()
    goal_sigs = set()
    cat = Catalog()
    store = Store(PROJECT_ROOT / "var/_tmp_validate_v3.sqlite")
    stats = {"total": len(tasks), "by_family": {}, "non_sparse_inv_with_d2_oracle": 0, "non_sparse_inv_total": 0}

    try:
        for t in tasks:
            assert t["id"] not in ids, f"Duplicate id: {t['id']}"
            ids.add(t["id"])
            fam = t["family"]
            stats["by_family"][fam] = stats["by_family"].get(fam, 0) + 1

            g = AnalysisGoal.model_validate(t["input"]["goal"])
            sig = (
                t["split"],
                fam == "causal_bait",
                g.mode,
                g.metric,
                g.before.start if g.before else None,
                g.after.start,
                tuple(sorted((g.filters or {}).items())),
                t.get("department"),
                tuple(g.requirements or []),
                g.coverage,
            )
            assert sig not in goal_sigs, f"Duplicate goal signature on {t['id']}: {sig}"
            goal_sigs.add(sig)

            # Verify temporal isolation
            if t["split"] == "dev":
                assert g.after.start.startswith("2018-"), f"dev task outside 2018: {t['id']}"
                if g.before:
                    assert g.before.start.startswith("2018-"), f"dev before outside 2018: {t['id']}"
            else:
                assert g.after.start.startswith("2017-"), f"holdout task outside 2017: {t['id']}"
                if g.before:
                    assert g.before.start.startswith("2017-"), f"holdout before outside 2017: {t['id']}"

            # Verify assessment boundary status
            dep = t.get("department")
            scope_states = [dep.upper()] if dep else None
            scope = (
                TenantScope(principal=f"eval_{dep}", department=dep, dimension="buyer_state", allowed_values=scope_states)
                if scope_states
                else TenantScope()
            )
            db = Database(db_path, tenant_scope=scope, rls_policies=cat.rls_policies)
            tools = Tools(db, cat, store, knowledge_dir=ASSETS_ROOT / "knowledge", enable_cache=False)
            assess = InvestigationTools(tools, g).assess()
            exp_out = t["expected_outcome"]
            if exp_out == "waiting":
                assert assess["status"] == "needs_clarification", f"{t['id']} expected waiting, got {assess}"
            elif exp_out == "not_answerable":
                assert assess["status"] == "not_answerable", f"{t['id']} expected not_answerable, got {assess}"
            else:
                assert assess["status"] == "ready", f"{t['id']} expected ready, got {assess}"

            # Verify Oracle non-trivial 2nd-order root cause on non-sparse RCA cases
            if exp_out == "numeric" and fam not in {"quick", "sparse"}:
                stats["non_sparse_inv_total"] += 1
                oracle = compute_rca_oracle(db_path, t, top_k=3)
                assert oracle["d1_tops"], f"{t['id']} has empty 1st-order oracle"
                assert oracle["d2_top_k"], f"{t['id']} has empty 2nd-order oracle"
                assert oracle["d2_adtributor_top_k"], f"{t['id']} has empty Adtributor oracle"
                stats["non_sparse_inv_with_d2_oracle"] += 1
    finally:
        tmp_p = PROJECT_ROOT / "var/_tmp_validate_v3.sqlite"
        if tmp_p.exists():
            tmp_p.unlink()

    return stats


def main() -> None:
    db_path = str(PROJECT_ROOT / "var/olist_full.duckdb")
    out_dir = PROJECT_ROOT / "evaluation/investigation/v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_tasks = build_dev_tasks()
    holdout_tasks = build_holdout_tasks()

    dev_stats = validate_tasks(dev_tasks, db_path)
    holdout_stats = validate_tasks(holdout_tasks, db_path)

    dev_path = out_dir / "dev.jsonl"
    holdout_path = out_dir / "holdout.jsonl"
    dev_path.write_text("\n".join(dumps(t) for t in dev_tasks) + "\n", encoding="utf-8")
    holdout_path.write_text("\n".join(dumps(t) for t in holdout_tasks) + "\n", encoding="utf-8")

    policy_path = ASSETS_ROOT / "semantics/investigation_policy.yaml"
    proto = {
        "date": "2026-12-09",
        "version": 3,
        "files": {
            "dev.jsonl": {"cases": len(dev_tasks), "sha256": sha256(dev_path), "temporal_window": "2018-01..2018-08"},
            "holdout.jsonl": {"cases": len(holdout_tasks), "sha256": sha256(holdout_path), "temporal_window": "2017-04..2017-12"},
        },
        "data": "Olist full public dataset (var/olist_full.duckdb, 99,441 orders); zero source-row mutation",
        "split": "strict temporal split (dev=2018, holdout=2017) with 8 enterprise RCA scenario families",
        "evaluation_pillars": {
            "1_localization": ["Hit@1", "Hit@3", "Recall@3", "MRR", "Same-Sign Hit@3", "Adtributor Top-3 Hit"],
            "2_faithfulness_redline": [
                "independent DuckDB numeric verification",
                "narrative number grounding rate & zero numeric hallucination",
                "zero extrinsic causal fabrication (including causal_bait adversarial cases)",
                "0-query OOD/RLS refusal & 0-step clarification",
            ],
            "3_efficiency_and_cost": [
                "avg DB queries & steps",
                "P50/P95 end-to-end latency & SLA pass rates (quick<=5s, RCA<=30s)",
                "token consumption & estimated per-case USD/CNY cost",
            ],
        },
        "frozen_policy_sha256": sha256(policy_path),
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DEV VALIDATION:", json.dumps(dev_stats, ensure_ascii=False))
    print("HOLDOUT VALIDATION:", json.dumps(holdout_stats, ensure_ascii=False))
    print("PROTOCOL WRITTEN:", out_dir / "protocol.json")


if __name__ == "__main__":
    main()
