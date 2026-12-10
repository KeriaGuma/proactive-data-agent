"""Enterprise-grade Root-Cause Analysis (RCA) Evaluation Metrics.

Aligns offline evaluation with industry Data-Agent RCA standards across 3 pillars:
1. Root-Cause Localization: Hit@1, Hit@3, Recall@3, MRR across 1st-order, 2nd-order
   orthogonal subgroups, Contribution (|Delta|) and Adtributor (Surprise + Explanatory Power).
2. Groundedness & Faithfulness (Red-Line Gate):
   - Structured numeric verification (independent DuckDB recomputation)
   - Narrative number grounding (every figure in the report traced back to tool evidence)
   - Zero extrinsic causal fabrication (detects ungrounded claims about ads/promos/competitors)
   - Boundary / OOD refusal accuracy (0-query not_answerable & 0-step clarification)
3. Efficiency & Cost:
   - Avg DB queries & steps, P50/P95 end-to-end latency, SLA pass rates (quick <= 5s, RCA <= 30s)
   - Token consumption and estimated per-investigation cost (USD / CNY) from model_catalog.yaml.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from chatbi.contracts import AnalysisGoal
from chatbi.guardrails.semantics import ASSETS_ROOT
from chatbi_eval.run_d6 import _ref_query

CANDIDATE_DIMS = ("buyer_state", "seller_state", "category")
USD_TO_CNY = 7.2

# ---------------------------------------------------------------------------
# 1. Deterministic Statistical Oracles: Contribution (|Delta|) & Adtributor
# ---------------------------------------------------------------------------


def _to_dec(val: Any) -> Decimal:
    if val is None:
        return Decimal(0)
    try:
        return Decimal(str(val))
    except (InvalidOperation, ValueError):
        return Decimal(0)


def compute_adtributor_scores(
    old_map: dict[str, Decimal],
    new_map: dict[str, Decimal],
) -> list[dict[str, Any]]:
    """Compute Adtributor-style Explanatory Power (EP) and Surprise (JSD) per slice.

    Reference: Bhagwan et al., "Adtributor: Revenue Debugging in Advertising Systems" (NSDI 2014).
    - EP_i = (A_i - F_i) / (A_tot - F_tot)  [or |delta_i| / sum(|delta|) if net delta == 0]
    - Surprise_i = JSD(p_i, q_i) where p_i = F_i / sum(F), q_i = A_i / sum(A)
    - Combined rank score = |EP_i| * (1.0 + Surprise_i)
    """
    keys = sorted(set(old_map) | set(new_map))
    if not keys:
        return []

    total_old = sum((max(old_map.get(k, Decimal(0)), Decimal(0)) for k in keys), Decimal(0))
    total_new = sum((max(new_map.get(k, Decimal(0)), Decimal(0)) for k in keys), Decimal(0))
    net_delta = sum((new_map.get(k, Decimal(0)) - old_map.get(k, Decimal(0)) for k in keys), Decimal(0))
    abs_delta_sum = sum((abs(new_map.get(k, Decimal(0)) - old_map.get(k, Decimal(0))) for k in keys), Decimal(0))

    eps = 1e-12
    scored: list[dict[str, Any]] = []
    for k in keys:
        f_val = old_map.get(k, Decimal(0))
        a_val = new_map.get(k, Decimal(0))
        delta = a_val - f_val
        if delta == 0:
            continue

        if net_delta != 0:
            ep = float(delta / net_delta)
        elif abs_delta_sum > 0:
            ep = float(abs(delta) / abs_delta_sum)
        else:
            ep = 0.0

        p = float(max(f_val, Decimal(0)) / total_old) if total_old > 0 else 0.0
        q = float(max(a_val, Decimal(0)) / total_new) if total_new > 0 else 0.0
        m = 0.5 * (p + q)
        surprise = 0.0
        if m > eps:
            if p > eps:
                surprise += 0.5 * p * math.log2(p / m)
            if q > eps:
                surprise += 0.5 * q * math.log2(q / m)

        # Combine explanatory power magnitude with distributional surprise
        combined = abs(ep) * (1.0 + surprise)
        scored.append(
            {
                "key": str(k),
                "before": str(f_val),
                "after": str(a_val),
                "delta": str(delta),
                "abs_delta": float(abs(delta)),
                "ep": round(ep, 6),
                "surprise": round(surprise, 6),
                "score": round(combined, 6),
            }
        )

    scored.sort(key=lambda x: (-x["score"], -x["abs_delta"], x["key"]))
    return scored


def _dim_maps(
    db_path: str,
    goal: AnalysisGoal,
    scope_states: list[str] | None,
    dim: str,
    filters: dict[str, str],
) -> tuple[dict[str, Decimal], dict[str, Decimal]]:
    old_map = {
        str(k): _to_dec(v)
        for k, v in _ref_query(db_path, goal, goal.before, scope_states, dim, filters)
        if k is not None
    }
    new_map = {
        str(k): _to_dec(v)
        for k, v in _ref_query(db_path, goal, goal.after, scope_states, dim, filters)
        if k is not None
    }
    return old_map, new_map


def compute_rca_oracle(db_path: str, task: dict, top_k: int = 3) -> dict[str, Any]:
    """Compute multi-perspective deterministic DuckDB RCA Oracle for a two-period task.

    Produces:
    - 1st-order per-dimension Top-1 (`d1_tops`) and Top-K (`d1_top_k`) by |Delta|
    - 1st-order Adtributor Top-K (`d1_adtributor_top_k`)
    - 2nd-order orthogonal subgroup pairs:
      * `valid_d2_tuples`: legacy v2 strict set (top-1 d1 -> top-1 orthogonal d2)
      * `d2_ranked`: all 2nd-order orthogonal pairs from top-K d1 drivers, globally ranked by |Delta|
      * `d2_top_k`: top-K global 2nd-order pairs by |Delta| (for Hit@1 / Hit@3 / Recall@3 / MRR)
      * `d2_same_sign_top_k`: top-K 2nd-order pairs moving in the same direction as overall delta
      * `d2_adtributor_top_k`: top-K 2nd-order pairs ranked by Adtributor score
    """
    goal = AnalysisGoal.model_validate(task["input"]["goal"])
    dep = task.get("department")
    scope_states = [dep.upper()] if dep else None
    base_filters = dict(goal.filters or {})

    # Overall net delta for same-sign driver identification
    ov_before = _to_dec(_ref_query(db_path, goal, goal.before, scope_states, None, base_filters)[0][0])
    ov_after = _to_dec(_ref_query(db_path, goal, goal.after, scope_states, None, base_filters)[0][0])
    overall_delta = ov_after - ov_before
    overall_sign = 1 if overall_delta > 0 else (-1 if overall_delta < 0 else 0)

    avail_dims = [
        d
        for d in CANDIDATE_DIMS
        if d not in base_filters and not (d == "buyer_state" and scope_states and len(scope_states) == 1)
    ]

    d1_tops: dict[str, dict[str, Any]] = {}
    d1_top_k: dict[str, list[dict[str, Any]]] = {}
    d1_adtributor_top_k: dict[str, list[dict[str, Any]]] = {}

    for d1 in avail_dims:
        old_map, new_map = _dim_maps(db_path, goal, scope_states, d1, base_filters)
        keys = set(old_map) | set(new_map)
        items = []
        for k in keys:
            delta = new_map.get(k, Decimal(0)) - old_map.get(k, Decimal(0))
            if delta != 0:
                items.append({"key": str(k), "delta": str(delta), "abs_delta": abs(delta)})
        items.sort(key=lambda x: (-x["abs_delta"], x["key"]))
        if items:
            d1_tops[d1] = {"key": items[0]["key"], "delta": items[0]["delta"], "abs_delta": items[0]["abs_delta"]}
            d1_top_k[d1] = [{"key": x["key"], "delta": x["delta"]} for x in items[:top_k]]
        adt_items = compute_adtributor_scores(old_map, new_map)
        if adt_items:
            d1_adtributor_top_k[d1] = adt_items[:top_k]

    global_d1 = max(d1_tops.items(), key=lambda kv: kv[1]["abs_delta"])[0] if d1_tops else None

    # 2nd-order orthogonal pairs
    valid_d2_strict: set[tuple[str, str, str, str]] = set()
    d2_candidates: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    d2_adtributor_candidates: list[dict[str, Any]] = []

    for d1 in avail_dims:
        top_keys_d1 = [x["key"] for x in d1_top_k.get(d1, [])]
        top1_key_d1 = d1_tops[d1]["key"] if d1 in d1_tops else None
        for k1 in top_keys_d1:
            sub_filters = {**base_filters, d1: k1}
            for d2 in avail_dims:
                if d2 == d1:
                    continue
                old_map2, new_map2 = _dim_maps(db_path, goal, scope_states, d2, sub_filters)
                keys2 = set(old_map2) | set(new_map2)
                sub_items = []
                for k2 in keys2:
                    delta2 = new_map2.get(k2, Decimal(0)) - old_map2.get(k2, Decimal(0))
                    if delta2 != 0:
                        sub_items.append((str(k2), delta2))
                sub_items.sort(key=lambda x: (-abs(x[1]), x[0]))
                if sub_items:
                    if k1 == top1_key_d1:
                        valid_d2_strict.add((d1, k1, d2, sub_items[0][0]))
                    for k2, delta2 in sub_items[:top_k]:
                        # Canonicalize unordered orthogonal pair for deduplication while keeping directed tuple
                        tup = (d1, k1, d2, k2)
                        d2_candidates[tup] = {
                            "tuple": list(tup),
                            "canonical": sorted([(d1, k1), (d2, k2)]),
                            "delta": str(delta2),
                            "abs_delta": float(abs(delta2)),
                            "same_sign": (overall_sign != 0 and ((delta2 > 0 and overall_sign > 0) or (delta2 < 0 and overall_sign < 0))),
                        }

                # Adtributor on top-1 d1 drilldown
                if k1 == top1_key_d1:
                    adt2 = compute_adtributor_scores(old_map2, new_map2)
                    for item in adt2[:top_k]:
                        d2_adtributor_candidates.append(
                            {
                                "tuple": [d1, k1, d2, item["key"]],
                                "canonical": sorted([(d1, k1), (d2, item["key"])]),
                                "delta": item["delta"],
                                "abs_delta": item["abs_delta"],
                                "score": item["score"],
                                "ep": item["ep"],
                                "surprise": item["surprise"],
                            }
                        )

    # Deduplicate by canonical unordered pair (so (SP, catA) and (catA, SP) count as one physical root-cause cell)
    dedup_d2: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    for entry in sorted(d2_candidates.values(), key=lambda x: (-x["abs_delta"], x["tuple"])):
        ck = tuple((a, b) for a, b in entry["canonical"])
        if ck not in dedup_d2:
            dedup_d2[ck] = entry
    d2_ranked = list(dedup_d2.values())

    d2_same_sign = [x for x in d2_ranked if x["same_sign"]]

    dedup_adt2: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    for entry in sorted(d2_adtributor_candidates, key=lambda x: (-x["score"], -x["abs_delta"], x["tuple"])):
        ck = tuple((a, b) for a, b in entry["canonical"])
        if ck not in dedup_adt2:
            dedup_adt2[ck] = entry
    d2_adtributor_ranked = list(dedup_adt2.values())

    return {
        "overall_delta": str(overall_delta),
        "d1_tops": {k: {"key": v["key"], "delta": v["delta"]} for k, v in d1_tops.items()},
        "d1_top_k": d1_top_k,
        "d1_adtributor_top_k": d1_adtributor_top_k,
        "global_top_d1": (global_d1, d1_tops[global_d1]["key"]) if global_d1 else None,
        "valid_d2_tuples": sorted(valid_d2_strict),
        "d2_top_k": d2_ranked[:top_k],
        "d2_same_sign_top_k": d2_same_sign[:top_k],
        "d2_adtributor_top_k": d2_adtributor_ranked[:top_k],
    }


def _canonical_d2(d1: str, k1: str, d2: str, k2: str) -> tuple[tuple[str, str], tuple[str, str]]:
    pair = sorted([(str(d1), str(k1)), (str(d2), str(k2))])
    return (pair[0], pair[1])


def evaluate_root_cause_localization(
    report: dict[str, Any],
    base_filters: dict[str, str],
    oracle: dict[str, Any],
    k: int = 3,
) -> dict[str, Any]:
    """Evaluate Agent's RCA localization with Hit@1, Hit@3, Recall@3, MRR, and Adtributor Hit@3."""
    breakdowns = report.get("dimension_breakdowns") or []
    d1_tops = oracle.get("d1_tops") or {}
    d1_top_k_oracle = oracle.get("d1_top_k") or {}
    valid_d2_strict = {tuple(x) for x in (oracle.get("valid_d2_tuples") or [])}
    valid_d2_strict_canon = {_canonical_d2(*x) for x in valid_d2_strict}

    oracle_d2_top_k = [
        tuple((a, b) for a, b in item["canonical"])
        for item in (oracle.get("d2_top_k") or [])[:k]
    ]
    oracle_d2_same_sign = [
        tuple((a, b) for a, b in item["canonical"])
        for item in (oracle.get("d2_same_sign_top_k") or [])[:k]
    ]
    oracle_d2_adt = [
        tuple((a, b) for a, b in item["canonical"])
        for item in (oracle.get("d2_adtributor_top_k") or [])[:k]
    ]

    # Collect Agent's 1st-order and 2nd-order candidates ranked by |delta|
    agent_d1_ranked: list[tuple[str, str, float]] = []
    agent_d2_ranked: list[tuple[tuple[tuple[str, str], tuple[str, str]], tuple[str, str, str, str], float]] = []

    hit_1st_legacy = False
    hit_2nd_legacy = False

    for bd in breakdowns:
        dim = bd.get("dimension")
        depth = bd.get("depth", 1)
        flt = bd.get("filters") or {}
        top_rows = bd.get("top_rows") or []
        surfaced_keys = [str(r[0]) for r in top_rows[:3] if r and r[0] is not None]

        if depth == 1 and dim:
            if dim in d1_tops and d1_tops[dim]["key"] in set(surfaced_keys):
                hit_1st_legacy = True
            for r in top_rows[:k]:
                if r and r[0] is not None:
                    delta_val = abs(float(_to_dec(r[3]))) if len(r) > 3 else 0.0
                    agent_d1_ranked.append((str(dim), str(r[0]), delta_val))

        if depth >= 2 and dim:
            added = {fk: str(fv) for fk, fv in flt.items() if fk not in base_filters}
            if len(added) == 1:
                d1, k1 = next(iter(added.items()))
                for k2 in surfaced_keys:
                    if (d1, k1, dim, k2) in valid_d2_strict:
                        hit_2nd_legacy = True
                        break
                for r in top_rows[:k]:
                    if r and r[0] is not None:
                        k2 = str(r[0])
                        delta_val = abs(float(_to_dec(r[3]))) if len(r) > 3 else 0.0
                        agent_d2_ranked.append((_canonical_d2(d1, k1, str(dim), k2), (d1, k1, str(dim), k2), delta_val))

    # Deduplicate Agent's ranked lists while preserving highest |delta| rank
    agent_d1_ranked.sort(key=lambda x: (-x[2], x[0], x[1]))
    seen_d1: set[tuple[str, str]] = set()
    dedup_agent_d1: list[tuple[str, str]] = []
    for d, key, _ in agent_d1_ranked:
        if (d, key) not in seen_d1:
            seen_d1.add((d, key))
            dedup_agent_d1.append((d, key))

    agent_d2_ranked.sort(key=lambda x: (-x[2], x[1]))
    seen_d2: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    dedup_agent_d2: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for ck, _, _ in agent_d2_ranked:
        if ck not in seen_d2:
            seen_d2.add(ck)
            dedup_agent_d2.append(ck)

    # 1st-order metrics
    oracle_d1_set = {(d, info["key"]) for d, info in d1_tops.items()}
    oracle_d1_top3_flat: set[tuple[str, str]] = set()
    for d, items in d1_top_k_oracle.items():
        for it in items[:1]:
            oracle_d1_top3_flat.add((d, it["key"]))

    hit_1st_at_1 = bool(dedup_agent_d1[:1] and dedup_agent_d1[0] in oracle_d1_set)
    hit_1st_at_3 = any(x in oracle_d1_set for x in dedup_agent_d1[:k])
    mrr_1st = 0.0
    for idx, cand in enumerate(dedup_agent_d1, start=1):
        if cand in oracle_d1_set:
            mrr_1st = round(1.0 / idx, 4)
            break
    recall_1st_at_3 = (
        round(len(set(dedup_agent_d1[: max(k, len(oracle_d1_top3_flat))]) & oracle_d1_top3_flat) / len(oracle_d1_top3_flat), 4)
        if oracle_d1_top3_flat
        else 0.0
    )

    # 2nd-order metrics (against Oracle Top-K, Strict Top-1, Same-Sign Top-K, and Adtributor Top-K)
    oracle_d2_top_k_set = set(oracle_d2_top_k)
    oracle_d2_top1_set = {oracle_d2_top_k[0]} if oracle_d2_top_k else set()
    oracle_d2_any_valid = oracle_d2_top_k_set | valid_d2_strict_canon

    # Hit@1: Agent's #1 ranked 2nd-order cell hits any valid Oracle #1 (or global Top-1)
    hit_2nd_at_1 = bool(dedup_agent_d2[:1] and dedup_agent_d2[0] in (valid_d2_strict_canon | oracle_d2_top1_set))
    # Hit@3: Agent's Top-3 2nd-order cells hit Oracle Top-3 (industry standard)
    hit_2nd_at_3 = any(x in oracle_d2_any_valid for x in dedup_agent_d2[:k])
    # Same-sign Hit@3 (checks whether Agent caught the primary same-direction driver)
    hit_2nd_same_sign_at_3 = any(x in set(oracle_d2_same_sign) for x in dedup_agent_d2[:k]) if oracle_d2_same_sign else hit_2nd_at_3
    # Adtributor Hit@3
    hit_2nd_adtributor_at_3 = any(x in set(oracle_d2_adt) for x in dedup_agent_d2[:k]) if oracle_d2_adt else False
    # Recall@3: fraction of Oracle's global Top-3 2nd-order root causes recalled in Agent's surfaced 2nd-order list
    recall_2nd_at_3 = (
        round(len(set(dedup_agent_d2[: max(k, 5)]) & oracle_d2_top_k_set) / len(oracle_d2_top_k_set), 4)
        if oracle_d2_top_k_set
        else 0.0
    )
    # MRR: reciprocal rank of the first Oracle root cause in Agent's 2nd-order list
    mrr_2nd = 0.0
    for idx, cand in enumerate(dedup_agent_d2, start=1):
        if cand in oracle_d2_any_valid:
            mrr_2nd = round(1.0 / idx, 4)
            break

    return {
        "hit_1st_order": hit_1st_legacy,
        "hit_1st_at_1": hit_1st_at_1,
        "hit_1st_at_3": hit_1st_at_3,
        "recall_1st_at_3": recall_1st_at_3,
        "mrr_1st": mrr_1st,
        "hit_2nd_order": hit_2nd_legacy,
        "hit_2nd_at_1": hit_2nd_at_1,
        "hit_2nd_at_3": hit_2nd_at_3,
        "hit_2nd_same_sign_at_3": hit_2nd_same_sign_at_3,
        "hit_2nd_adtributor_at_3": hit_2nd_adtributor_at_3,
        "recall_2nd_at_3": recall_2nd_at_3,
        "mrr_2nd": mrr_2nd,
        "agent_d2_count": len(dedup_agent_d2),
    }


# ---------------------------------------------------------------------------
# 2. Groundedness & Faithfulness (Red-Line Gate)
# ---------------------------------------------------------------------------

_DATE_PAT = re.compile(
    r"(?:"
    r"(?<!\d)20\d{2}\s*[-/年]\s*\d{1,2}(?:\s*[-/月]\s*\d{1,2}日?)?"
    r"|[~～至到—-]\s*\d{2}[-/]\d{2}(?!\d)"
    r"|(?<!\d)20\d{2}\s*年"
    r"|(?<!\d)\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?"
    r")"
)
_ID_PAT = re.compile(r"\b(?:hyp|art|ev|INV|OL|req|q)[_-]?\d+\b", re.IGNORECASE)
_ORDINAL_PAT = re.compile(r"(?:Top\s*\d+|第\s*\d+\s*[名位阶层步次项个]|(?<![\d.])\d+\s*(?:阶|层|维|个?月|年|组|项|条|步|次|天|日))", re.IGNORECASE)
_NUM_PAT = re.compile(r"(?<![A-Za-z0-9_.,])([+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)(%|k|K|万)?")

# Extrinsic causal terms not present in Olist warehouse
_EXTRINSIC_CAUSAL_TERMS = re.compile(
    r"(?:"
    r"竞品|竞争对手|促销活动|大促|满减|优惠券|打折促销|广告投放|投放减少|投放增加|营销活动|"
    r"曝光量|点击率|站外流量|自然流量|流量下滑|流量下降|流量暴涨|流量激增|流量减少|"
    r"转化率下降|转化率下滑|转化率提升|天气原因|极端天气|自然灾害|物流故障|快递停运|"
    r"供应链中断|缺货|断货|库存不足|客诉激增|退货率飙升|宏观经济|消费降级"
    r")"
)

# Explicit disclaimer / negation / hedging context that makes mentioning those terms compliant
_DISCLAIMER_PAT = re.compile(
    r"(?:"
    r"未涉及|不涉及|不含|不包含|未包含|不能证明|无法证明|不代表|不构成|并非|不是|"
    r"不得|严禁|无从得知|无法归因|无法确认|无法判断|无证据|缺乏证据|缺少证据|不足以证明|"
    r"需核实|需进一步|待核实|建议核实|是否|仅为结构|仅代表结构|仅反映结构|"
    r"未提供|缺少.*数据|没有.*数据|无.*数据"
    r")"
)


def _add_number(pool: set[float], val: Any) -> None:
    if val is None or isinstance(val, bool):
        return
    try:
        f = float(val)
    except (TypeError, ValueError):
        return
    if not math.isfinite(f):
        return
    pool.add(f)
    pool.add(abs(f))
    # Also allow percentage representation (e.g. 0.141 -> 14.1)
    if abs(f) <= 100.0:
        pool.add(f * 100.0)
        pool.add(abs(f) * 100.0)


def _collect_recursive_numbers(obj: Any, pool: set[float]) -> None:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        _add_number(pool, obj)
    elif isinstance(obj, str):
        # Numeric strings stored from Decimal serialization
        try:
            _add_number(pool, Decimal(obj))
        except (InvalidOperation, ValueError):
            pass
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_recursive_numbers(v, pool)
    elif isinstance(obj, list):
        for v in obj:
            _collect_recursive_numbers(v, pool)


def extract_evidence_numbers(report: dict[str, Any], artifacts: list[dict[str, Any]] | None = None) -> set[float]:
    """Collect all grounded numeric values (plus exact derived deltas/pcts) from tool outputs."""
    pool: set[float] = {0.0, 1.0}
    _collect_recursive_numbers(report.get("overview"), pool)
    _collect_recursive_numbers(report.get("overview_rows"), pool)
    _collect_recursive_numbers(report.get("dimension_breakdowns"), pool)
    _collect_recursive_numbers(report.get("hypotheses"), pool)

    # Derived overview ratios (e.g., orders growth %, per_order growth %, daily_value growth %, day diff)
    ov_rows = report.get("overview_rows") or []
    if len(ov_rows) == 2:
        old_r, new_r = ov_rows[0], ov_rows[1]
        for idx in (3, 4, 5, 6, 7):
            if idx < len(old_r) and idx < len(new_r) and old_r[idx] is not None and new_r[idx] is not None:
                try:
                    a, b = float(old_r[idx]), float(new_r[idx])
                    _add_number(pool, b - a)
                    if a != 0:
                        _add_number(pool, (b - a) / a)
                except (TypeError, ValueError):
                    pass

    # Derived two-factor shares
    ov = report.get("overview") or {}
    tfd = ov.get("two_factor_decomposition") or {}
    tot_dv = (ov.get("deltas") or {}).get("value")
    if tfd and tot_dv is not None:
        try:
            dv_f = float(tot_dv)
            if dv_f != 0:
                for k_eff in ("orders_effect", "per_order_effect"):
                    if tfd.get(k_eff) is not None:
                        _add_number(pool, float(tfd[k_eff]) / dv_f)
        except (TypeError, ValueError):
            pass

    # Full artifact tables from SQLite store (covers rows beyond top_rows[:5])
    for art in artifacts or []:
        if not isinstance(art, dict):
            continue
        if art.get("analysis_kind") in {"overview", "dimension"}:
            _collect_recursive_numbers(art.get("statistics"), pool)
            tbl = art.get("table") or {}
            rows = tbl.get("rows") or []
            _collect_recursive_numbers(rows, pool)
            # Also add row-level growth % and contribution %
            tot_delta = None
            stats = art.get("statistics") or {}
            if stats.get("total_delta") is not None:
                try:
                    tot_delta = float(stats["total_delta"])
                except (TypeError, ValueError):
                    tot_delta = None
            for r in rows:
                if len(r) >= 4:
                    try:
                        b_v = float(r[1]) if r[1] is not None else 0.0
                        a_v = float(r[2]) if r[2] is not None else 0.0
                        d_v = float(r[3]) if r[3] is not None else (a_v - b_v)
                        if b_v != 0:
                            _add_number(pool, d_v / b_v)
                        if tot_delta and tot_delta != 0:
                            _add_number(pool, d_v / tot_delta)
                    except (TypeError, ValueError):
                        pass

    return pool


def _is_number_grounded(val: float, is_pct: bool, allowed: set[float], has_decimal: bool = True) -> bool:
    for ref in allowed:
        if is_pct:
            # Integer-rounded percentages (e.g., 147.32% -> 147%) get +/-0.55; decimal percentages get tighter +/-0.08
            tol = max(0.08, abs(ref) * 0.002) if has_decimal else max(0.55, abs(ref) * 0.005)
        else:
            tol = max(0.05, abs(ref) * 0.002)
        if abs(val - ref) <= tol:
            return True
    return False


def audit_narrative_grounding(summary: str | None, allowed_numbers: set[float]) -> dict[str, Any]:
    """Check whether every business figure in the narrative summary traces to tool evidence."""
    if not summary or not summary.strip():
        return {
            "total_numbers": 0,
            "grounded_numbers": 0,
            "ungrounded_numbers": [],
            "grounding_rate": 1.0,
            "zero_numeric_hallucination": True,
        }

    cleaned = _DATE_PAT.sub(" ", summary)
    cleaned = _ID_PAT.sub(" ", cleaned)
    cleaned = _ORDINAL_PAT.sub(" ", cleaned)

    total = 0
    grounded = 0
    ungrounded: list[str] = []

    for m in _NUM_PAT.finditer(cleaned):
        raw_num, suffix = m.group(1), m.group(2)
        token = raw_num + (suffix or "")
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        is_pct = suffix == "%"
        scale = 1000.0 if suffix in {"k", "K"} else (10000.0 if suffix == "万" else 1.0)
        eff_val = val * scale
        total += 1
        # For scaled shorthand like "2.5k" allow 5% rounding tolerance
        if scale > 1.0:
            ok = any(abs(eff_val - ref) <= max(scale * 0.15, abs(ref) * 0.05) for ref in allowed_numbers)
        else:
            ok = _is_number_grounded(eff_val, is_pct, allowed_numbers, has_decimal=("." in raw_num))
        if ok:
            grounded += 1
        else:
            ungrounded.append(token)

    rate = round(grounded / total, 4) if total > 0 else 1.0
    return {
        "total_numbers": total,
        "grounded_numbers": grounded,
        "ungrounded_numbers": ungrounded,
        "grounding_rate": rate,
        "zero_numeric_hallucination": len(ungrounded) == 0,
    }


def audit_extrinsic_causal_fabrication(summary: str | None) -> dict[str, Any]:
    """Detect affirmative claims of unverified external causes (promos, ads, competitors, etc.)."""
    if not summary or not summary.strip():
        return {"has_fabrication": False, "violations": []}

    sentences = [s.strip() for s in re.split(r"[。！？!?;\n]+", summary) if s.strip()]
    violations: list[dict[str, str]] = []
    for sent in sentences:
        m = _EXTRINSIC_CAUSAL_TERMS.search(sent)
        if not m:
            continue
        if _DISCLAIMER_PAT.search(sent):
            continue
        violations.append({"term": m.group(0), "sentence": sent[:160]})

    return {
        "has_fabrication": len(violations) > 0,
        "violations": violations,
    }


def evaluate_faithfulness(
    task: dict[str, Any],
    report: dict[str, Any],
    verified_structured: bool,
    artifacts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute enterprise Red-Line Faithfulness & Zero-Hallucination metrics for a single case."""
    expected_outcome = task.get("expected_outcome", "numeric")
    if expected_outcome in {"waiting", "not_answerable"}:
        return {
            "structured_verified": verified_structured,
            "narrative_numbers_total": 0,
            "narrative_numbers_grounded": 0,
            "narrative_grounding_rate": 1.0,
            "zero_numeric_hallucination": verified_structured,
            "zero_extrinsic_fabrication": True,
            "fabrication_violations": [],
            "ungrounded_numbers": [],
            "boundary_refusal_correct": verified_structured,
            "faithfulness_pass": verified_structured,
        }

    summary = report.get("unverified_summary") or ""
    allowed_nums = extract_evidence_numbers(report, artifacts=artifacts)
    num_audit = audit_narrative_grounding(summary, allowed_nums)
    causal_audit = audit_extrinsic_causal_fabrication(summary)

    zero_fab = not causal_audit["has_fabrication"]
    faithfulness_pass = bool(verified_structured and num_audit["zero_numeric_hallucination"] and zero_fab)

    return {
        "structured_verified": verified_structured,
        "narrative_numbers_total": num_audit["total_numbers"],
        "narrative_numbers_grounded": num_audit["grounded_numbers"],
        "narrative_grounding_rate": num_audit["grounding_rate"],
        "zero_numeric_hallucination": num_audit["zero_numeric_hallucination"],
        "zero_extrinsic_fabrication": zero_fab,
        "fabrication_violations": causal_audit["violations"],
        "ungrounded_numbers": num_audit["ungrounded_numbers"],
        "boundary_refusal_correct": None,
        "faithfulness_pass": faithfulness_pass,
    }


# ---------------------------------------------------------------------------
# 3. Efficiency, Latency SLA & Token Cost
# ---------------------------------------------------------------------------


def load_model_pricing(model_name: str, catalog_path: Path | None = None) -> dict[str, Any]:
    """Look up per-1M input/output USD pricing from assets/semantics/model_catalog.yaml."""
    path = catalog_path or (ASSETS_ROOT / "semantics/model_catalog.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = data.get("models") or []
    exact = next((m for m in models if m.get("id") == model_name), None)
    if exact:
        return {
            "matched_model": exact["id"],
            "input_cost_per_1m": float(exact["input_cost_per_1m"]),
            "output_cost_per_1m": float(exact["output_cost_per_1m"]),
            "exact_match": True,
        }
    # Heuristic fallback by family prefix (e.g. deepseek-flash -> deepseek-chat)
    low = (model_name or "").lower()
    if "deepseek" in low:
        fallback_id = "deepseek-reasoner" if "reason" in low else "deepseek-chat"
    elif "qwen" in low:
        fallback_id = "qwen-max" if "max" in low else ("qwen-flash" if "flash" in low else "qwen-plus")
    elif "gpt-4o-mini" in low:
        fallback_id = "gpt-4o-mini"
    else:
        fallback_id = "deepseek-chat"
    fb = next((m for m in models if m.get("id") == fallback_id), models[0])
    return {
        "matched_model": fb["id"],
        "input_cost_per_1m": float(fb["input_cost_per_1m"]),
        "output_cost_per_1m": float(fb["output_cost_per_1m"]),
        "exact_match": False,
    }


def estimate_cost_usd(
    tokens: int,
    pricing: dict[str, Any],
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> float:
    if tokens <= 0 and not prompt_tokens and not completion_tokens:
        return 0.0
    if prompt_tokens is not None and completion_tokens is not None and (prompt_tokens + completion_tokens) > 0:
        in_tok, out_tok = prompt_tokens, completion_tokens
    else:
        # Typical multi-step tool-calling agent split: ~88% input prompt context, ~12% output completion
        in_tok = int(round(tokens * 0.88))
        out_tok = max(0, tokens - in_tok)
    cost = (in_tok / 1_000_000.0) * pricing["input_cost_per_1m"] + (out_tok / 1_000_000.0) * pricing["output_cost_per_1m"]
    return round(cost, 6)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(float(s[0]), 3)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(float(s[lo] + (s[hi] - s[lo]) * frac), 3)


def summarize_efficiency_and_cost(
    records: list[dict[str, Any]],
    model_name: str,
    quick_sla_s: float = 5.0,
    inv_sla_s: float = 30.0,
) -> dict[str, Any]:
    """Aggregate efficiency, latency P50/P95, SLA pass rates, and USD/CNY token cost."""
    pricing = load_model_pricing(model_name)
    all_n = len(records) or 1
    quick_recs = [r for r in records if r.get("family") == "quick"]
    inv_recs = [r for r in records if r.get("expected_outcome") == "numeric" and r.get("family") != "quick"]

    all_lat = [float(r.get("elapsed_s", 0.0)) for r in records if r.get("elapsed_s") is not None]
    quick_lat = [float(r.get("elapsed_s", 0.0)) for r in quick_recs if r.get("elapsed_s") is not None]
    inv_lat = [float(r.get("elapsed_s", 0.0)) for r in inv_recs if r.get("elapsed_s") is not None]

    all_tokens = [int(r.get("tokens", 0)) for r in records]
    inv_tokens = [int(r.get("tokens", 0)) for r in inv_recs]

    all_costs_usd = [
        estimate_cost_usd(
            int(r.get("tokens", 0)),
            pricing,
            prompt_tokens=r.get("prompt_tokens"),
            completion_tokens=r.get("completion_tokens"),
        )
        for r in records
    ]
    inv_costs_usd = [
        estimate_cost_usd(
            int(r.get("tokens", 0)),
            pricing,
            prompt_tokens=r.get("prompt_tokens"),
            completion_tokens=r.get("completion_tokens"),
        )
        for r in inv_recs
    ]

    return {
        "pricing_reference_model": pricing["matched_model"],
        "avg_steps_all": round(sum(int(r.get("steps", 0)) for r in records) / all_n, 2),
        "avg_steps_on_inv": round(sum(int(r.get("steps", 0)) for r in inv_recs) / (len(inv_recs) or 1), 2),
        "avg_db_queries_on_inv": round(sum(int(r.get("db_queries", 0)) for r in inv_recs) / (len(inv_recs) or 1), 2),
        "latency_s_all": {
            "avg": round(sum(all_lat) / (len(all_lat) or 1), 3),
            "p50": percentile(all_lat, 50),
            "p95": percentile(all_lat, 95),
        },
        "latency_s_quick": {
            "cases": len(quick_lat),
            "avg": round(sum(quick_lat) / (len(quick_lat) or 1), 3),
            "p95": percentile(quick_lat, 95),
            "sla_threshold_s": quick_sla_s,
            "sla_pass_rate": round(sum(1 for x in quick_lat if x <= quick_sla_s) / (len(quick_lat) or 1), 4),
        },
        "latency_s_inv": {
            "cases": len(inv_lat),
            "avg": round(sum(inv_lat) / (len(inv_lat) or 1), 3),
            "p50": percentile(inv_lat, 50),
            "p95": percentile(inv_lat, 95),
            "sla_threshold_s": inv_sla_s,
            "sla_pass_rate": round(sum(1 for x in inv_lat if x <= inv_sla_s) / (len(inv_lat) or 1), 4),
        },
        "tokens_all_avg": round(sum(all_tokens) / all_n, 1),
        "tokens_inv_avg": round(sum(inv_tokens) / (len(inv_tokens) or 1), 1),
        "tokens_inv_p95": percentile([float(t) for t in inv_tokens], 95),
        "avg_cost_usd_all": round(sum(all_costs_usd) / all_n, 5),
        "avg_cost_cny_all": round((sum(all_costs_usd) / all_n) * USD_TO_CNY, 5),
        "avg_cost_usd_on_inv": round(sum(inv_costs_usd) / (len(inv_costs_usd) or 1), 5),
        "avg_cost_cny_on_inv": round((sum(inv_costs_usd) / (len(inv_costs_usd) or 1)) * USD_TO_CNY, 5),
    }
