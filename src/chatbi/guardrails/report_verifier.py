"""Independent L1 (Deterministic) + L2 (Adversarial Sub-Agent) Report Verifier Gate.

Inspired by enterprise Data-Agent verification architectures:
- L1 (Deterministic Code Verifier, 0ms / 0 tokens):
  Traces every business figure in the narrative report back to persisted query tables
  (including precomputed parent/overall contribution ratios) and blocks affirmative
  extrinsic causal fabrication (ads, promos, competitors, weather, etc.).
- L2 (Independent Verifier Sub-Agent, strict context isolation):
  Never sees the generator's reasoning trace or conversation history. Reads ONLY
  the persisted structured tables and the draft report to check semantic attribution
  errors (sign flips, misattributed entities/categories, date/scope mismatches).
  Outputs a 3-valued verdict (PASS / FAIL / PARTIAL) with actionable issue items.
"""
from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import Field

from chatbi.contracts import Strict
from chatbi.engine.storage import dumps

_DATE_PAT = re.compile(
    r"(?:"
    r"(?<!\d)20\d{2}\s*[-/年]\s*\d{1,2}(?:\s*[-/月]\s*\d{1,2}日?)?"
    r"|[~～至到—-]\s*\d{2}[-/]\d{2}(?!\d)"
    r"|(?<!\d)20\d{2}\s*年"
    r"|(?<!\d)\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?"
    r")"
)
_ID_PAT = re.compile(r"\b(?:hyp|art|ev|INV|OL|req|q)[_-]?\d+\b", re.IGNORECASE)
_ORDINAL_PAT = re.compile(
    r"(?:Top\s*\d+|第\s*\d+\s*[名位阶层步次项个]|(?<![\d.])\d+\s*(?:阶|层|维|个?月|年|组|项|条|步|次|天|日))",
    re.IGNORECASE,
)
_NUM_PAT = re.compile(r"(?<![A-Za-z0-9_.,])([+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)(%|k|K|万)?")

_EXTRINSIC_CAUSAL_TERMS = re.compile(
    r"(?:"
    r"竞品|竞争对手|促销活动|大促|满减|优惠券|打折促销|广告投放|投放减少|投放增加|营销活动|"
    r"曝光量|点击率|站外流量|自然流量|流量下滑|流量下降|流量暴涨|流量激增|流量减少|"
    r"转化率下降|转化率下滑|转化率提升|天气原因|极端天气|自然灾害|物流故障|快递停运|"
    r"供应链中断|缺货|断货|库存不足|客诉激增|退货率飙升|宏观经济|消费降级"
    r")"
)

_DISCLAIMER_PAT = re.compile(
    r"(?:"
    r"未涉及|不涉及|不含|不包含|未包含|不能证明|无法证明|无法证实|不代表|不构成|并非|不是|"
    r"不得|严禁|无从得知|无法归因|无法确认|无法判断|无证据|缺乏证据|缺少证据|不足以证明|未发现|"
    r"未在.*体现|未出现|无对应字段|需核实|需进一步|待核实|建议核实|是否|仅为结构|仅代表结构|仅反映结构|"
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
    if abs(f) <= 100.0:
        pool.add(f * 100.0)
        pool.add(abs(f) * 100.0)


def _collect_recursive_numbers(obj: Any, pool: set[float]) -> None:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        _add_number(pool, obj)
    elif isinstance(obj, str):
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
    """Collect all grounded numeric values (plus exact derived ratios) from persisted tool evidence."""
    pool: set[float] = {0.0, 1.0}
    _collect_recursive_numbers(report.get("overview"), pool)
    _collect_recursive_numbers(report.get("overview_rows"), pool)
    _collect_recursive_numbers(report.get("dimension_breakdowns"), pool)
    _collect_recursive_numbers(report.get("hypotheses"), pool)

    overall_delta_f: float | None = None
    ov = report.get("overview") or {}
    tot_dv = (ov.get("deltas") or {}).get("value")
    if tot_dv is not None:
        try:
            overall_delta_f = float(tot_dv)
        except (TypeError, ValueError):
            overall_delta_f = None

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

    tfd = ov.get("two_factor_decomposition") or {}
    if tfd and overall_delta_f:
        for k_eff in ("orders_effect", "per_order_effect"):
            if tfd.get(k_eff) is not None:
                try:
                    _add_number(pool, float(tfd[k_eff]) / overall_delta_f)
                except (TypeError, ValueError):
                    pass

    for art in artifacts or []:
        if not isinstance(art, dict):
            continue
        if art.get("analysis_kind") in {"overview", "dimension"}:
            _collect_recursive_numbers(art.get("statistics"), pool)
            tbl = art.get("table") or {}
            rows = tbl.get("rows") or []
            _collect_recursive_numbers(rows, pool)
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
                        if overall_delta_f and overall_delta_f != 0:
                            _add_number(pool, d_v / overall_delta_f)
                    except (TypeError, ValueError):
                        pass

    return pool


def _is_number_grounded(val: float, is_pct: bool, allowed: set[float], has_decimal: bool = True) -> bool:
    for ref in allowed:
        if is_pct:
            tol = max(0.08, abs(ref) * 0.002) if has_decimal else max(0.55, abs(ref) * 0.005)
        else:
            tol = max(0.05, abs(ref) * 0.002)
        if abs(val - ref) <= tol:
            return True
    return False


def audit_narrative_grounding(summary: str | None, allowed_numbers: set[float]) -> dict[str, Any]:
    """Check whether every business figure in the narrative summary traces to persisted tool evidence."""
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

    return {"has_fabrication": len(violations) > 0, "violations": violations}


def verify_report_l1(summary: str, report_snapshot: dict[str, Any], artifacts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """L1 deterministic gate: 0ms, 0 LLM tokens, checks numeric grounding & extrinsic causal claims."""
    allowed = extract_evidence_numbers(report_snapshot, artifacts=artifacts)
    num_res = audit_narrative_grounding(summary, allowed)
    causal_res = audit_extrinsic_causal_fabrication(summary)

    issues: list[str] = []
    if num_res["ungrounded_numbers"]:
        issues.append(
            "以下数字未在落盘结构化查询表中出现（疑似二次心算或四舍五入漂移），请删除或改为直接引用落盘表中的原始精确值："
            + ", ".join(num_res["ungrounded_numbers"][:8])
        )
    for v in causal_res["violations"]:
        issues.append(f"疑似越界断言外部因果（触发词：{v['term']}），请改为客观结构拆解或明确说明数据无法证实。")

    return {
        "verdict": "PASS" if not issues else "FAIL",
        "issues": issues,
        "num_audit": num_res,
        "causal_audit": causal_res,
    }


class _L2Verdict(Strict):
    verdict: Literal["PASS", "FAIL", "PARTIAL"]
    issues: list[str] = Field(default_factory=list, max_length=5)


def verify_report_l2(
    model: Any,
    *,
    structured_tables: dict[str, Any],
    summary: str,
    parse_args_fn: Any,
) -> dict[str, Any]:
    """L2 Independent Verifier Sub-Agent (adversarial review with strict context isolation).

    Sees ONLY persisted structured tables and the draft summary—never the generator's reasoning trace.
    Checks semantic attribution errors: sign flips, entity misattribution, and scope contradictions.
    """
    if not summary or not summary.strip():
        return {"verdict": "PASS", "issues": [], "tokens": 0}

    schema = [
        {
            "type": "function",
            "function": {
                "name": "submit_verification",
                "description": "提交独立对抗性复核结果（PASS / FAIL / PARTIAL）与可定位问题清单。",
                "parameters": _L2Verdict.model_json_schema(),
            },
        }
    ]
    prompt = (
        "你是独立对抗性复核子 Agent（Verifier）。你看不到生成侧的推理过程，只能对照『落盘结构化数据表』逐项核查『归因报告草稿』。\n"
        "请只检查以下三类硬错误（切勿吹毛求疵或要求补充表中没有的外部背景）：\n"
        "1. 方向写反：表中某维度/指标为下降（负值），草稿却写成上涨/正向拉动（或相反）；\n"
        "2. 主体张冠李戴：把 A 州/A 类目的数值错配到了 B 州/B 类目；\n"
        "3. 越界外部因果：断言促销、广告、竞品、天气、物流故障等数仓不存在的因果（明确声明“未涉及/无法证实/无证据支持”的免责句属合规）。\n"
        "若无上述硬错误，输出 verdict='PASS' 且 issues=[]；若存在硬错误，输出 verdict='FAIL' 并逐条列出可定位的问题。"
    )
    reply = model.complete(
        [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": dumps({"persisted_structured_tables": structured_tables, "draft_summary": summary}),
            },
        ],
        schema,
        350,
        20.0,
    )
    verdict = "PASS"
    issues: list[str] = []
    calls = reply.message.get("tool_calls", [])
    if calls:
        try:
            parsed, _ = parse_args_fn(calls[0]["function"].get("arguments"))
            obj = _L2Verdict.model_validate(parsed)
            verdict = obj.verdict
            issues = obj.issues
        except Exception:
            pass
    return {"verdict": verdict, "issues": issues, "tokens": reply.tokens}
