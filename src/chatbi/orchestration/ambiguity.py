"""State-driven pre-query ambiguity detector, QuerySlotProfile, and deterministic OOD refusal gate."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Enterprise rules R3 (valid orders) and R6 (buyer state) explicitly supply defaults.
CATALOG_DEFAULT_TERMS = {"订单数", "地区"}

# Domain concepts explicitly outside the Olist read-only warehouse schema (no cost/profit/ad/inventory/traffic tables).
_OOD_CONCEPT_PATTERNS: list[tuple[str, re.Pattern[str], list[str]]] = [
    ("利润/毛利/成本", re.compile(r"(毛利率?|净利润|利润率?|营业成本|成本价|进货价|profit|margin|cogs)", re.I), ["gmv", "item_sales", "freight_total"]),
    ("退货/退款事件", re.compile(r"(退货率?|退款金额|退款率|售后退换|refund|return_rate)", re.I), ["cancel_rate", "orders"]),
    ("广告投放/流量转化", re.compile(r"(广告\s*roi|投产比|点击率|\bctr\b|转化率|\bcvr\b|曝光量|\bdau\b|\bmau\b|uv|pv|获客成本|\bcac\b)", re.I), ["orders", "gmv", "repeat_rate"]),
    ("库存/仓储/坪效", re.compile(r"(库存周转|现货库存|缺货率|仓库库存|坪效|线下门店|inventory|stockout)", re.I), ["items_sold", "on_time_rate", "delivery_days"]),
    ("竞品/外部市场", re.compile(r"(竞品|市场份额|行业大盘|competitor|market\s*share)", re.I), ["gmv", "orders"]),
]

_TIME_EXPR = re.compile(
    r"(\d{4}\s*[-年/]|201[678]|最近\s*\d+\s*[天日周月]|过去\s*\d+\s*[天日周月]|全年|全量|历史上|各月|每月|按月|同比|环比)",
    re.I,
)
_GRAIN_EXPR = re.compile(
    r"(按\s*(?:州|省|大区|类目|品类|月|日|年|支付方式|卖家|买家)|分\s*(?:州|类目|品类|月|支付)|每个|各个|top\s*\d+|前\s*\d+)",
    re.I,
)

# Explicit contextual disambiguators indicating the user already specified the slot.
_SLOT_DISAMBIGUATORS: dict[str, re.Pattern[str]] = {
    "销售额": re.compile(r"(gmv|item_sales|paid_amount|商品销售额|商品金额|不含运费|含运费|实付|支付金额|货款|price)", re.I),
    "最近": re.compile(r"(\d{4}\s*[-年/]|最近\s*\d+\s*[天日周月]|过去\s*\d+\s*[天日周月]|\d+\s*月\s*\d+\s*[日号])", re.I),
    "增长": re.compile(r"(环比|同比|\d{4}[-年/].*(?:对比|相比|和|与|至)|\bvs\b|两期)", re.I),
    "好评": re.compile(r"([45]\s*分|>=?\s*[45]|positive_rate)", re.I),
    "配送时长": re.compile(r"(下单到|交给物流|发货到|delivery_days|shipping_days|carrier)", re.I),
    "热销": re.compile(r"(件数|销量|items_sold|gmv|成交额|金额).*(?:前\s*\d+|top\s*\d+)|(?:前\s*\d+|top\s*\d+).*(?:件数|销量|items_sold|gmv|成交额|金额)", re.I),
    "复购": re.compile(r"(2\s*单|两单|>=?\s*2|repeat_rate|历史上买过)", re.I),
    "大客户": re.compile(r"(超过\s*\d+|前\s*\d+%|top\s*\d+%|>=\s*\d+)", re.I),
}


@dataclass(frozen=True)
class AmbiguitySignal:
    term: str
    matched_phrase: str
    question: str
    candidates: list[str]


def detect_unresolved_ambiguities(
    question: str,
    ambiguous_terms: list[dict],
    prior_clarifications: list[dict] | None = None,
) -> list[AmbiguitySignal]:
    """Identify genuinely unresolved business ambiguities without over-asking on clear prompts."""
    clar_list = prior_clarifications or []
    resolved_terms = {c.get("term", "").strip() for c in clar_list}
    # If clear question explicitly specifies output columns (`返回...列`), treat metric/rank shape as clear
    has_explicit_schema = bool(re.search(r"返回\s*(?:(?:一|两|二|三|四|\d+)\s*列|列\s*[：:]|[`a-z_])", question, re.I))
    if has_explicit_schema:
        return []

    combined_context = question + " " + " ".join(c.get("answer", "") for c in clar_list)
    signals: list[AmbiguitySignal] = []
    lower_q = question.lower()
    for entry in ambiguous_terms:
        canonical = entry["term"]
        if canonical in CATALOG_DEFAULT_TERMS or canonical in resolved_terms:
            continue
        phrases = [canonical, *entry.get("also", [])]
        matched = next((p for p in phrases if p.lower() in lower_q), None)
        if not matched:
            continue
        disambiguator = _SLOT_DISAMBIGUATORS.get(canonical)
        if disambiguator and disambiguator.search(combined_context):
            continue
        signals.append(
            AmbiguitySignal(
                term=canonical,
                matched_phrase=matched,
                question=entry["question"],
                candidates=list(entry.get("candidates", [])),
            )
        )
    return signals


class QuerySlotProfile(BaseModel):
    """Structured pre-query uncertainty profile classifying a request into ready / ambiguous / out_of_domain."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["ready", "ambiguous", "out_of_domain"]
    metric_slot_resolved: bool
    time_window_resolved: bool
    grain_specified: bool
    unresolved_terms: list[str] = Field(default_factory=list)
    clarification_cards: list[dict] = Field(default_factory=list)
    ood_reason: str | None = None
    nearest_supported_metrics: list[str] = Field(default_factory=list)


def assess_query_uncertainty(
    question: str,
    ambiguous_terms: list[dict],
    *,
    prior_clarifications: list[dict] | None = None,
    supported_metrics: list[str] | None = None,
) -> QuerySlotProfile:
    """Assess slot completeness and out-of-domain boundaries before spending LLM tokens."""
    clar_list = prior_clarifications or []
    combined = question + " " + " ".join(c.get("answer", "") for c in clar_list)
    supported_set = set(supported_metrics or [])

    # 1. Deterministic OOD check (zero LLM cost refusal when user asks for non-existent warehouse concepts)
    has_explicit_schema = bool(re.search(r"返回\s*(?:(?:一|两|二|三|四|\d+)\s*列|列\s*[：:]|[`a-z_])", question, re.I))
    if not has_explicit_schema and not clar_list:
        for concept_label, pat, nearest in _OOD_CONCEPT_PATTERNS:
            m = pat.search(question)
            if m:
                suggestions = [x for x in nearest if not supported_set or x in supported_set] or nearest
                return QuerySlotProfile(
                    decision="out_of_domain",
                    metric_slot_resolved=False,
                    time_window_resolved=bool(_TIME_EXPR.search(combined)),
                    grain_specified=bool(_GRAIN_EXPR.search(combined)),
                    ood_reason=(
                        f"当前数仓与语义目录未包含「{concept_label}」相关底层数据（命中词：{m.group(0)}），"
                        "为防止幻觉编造口径，已按 Grounding 原则拒答。"
                    ),
                    nearest_supported_metrics=suggestions,
                )

    # 2. Structured ambiguity slot detection
    signals = detect_unresolved_ambiguities(question, ambiguous_terms, prior_clarifications=clar_list)
    cards = [
        {
            "term": s.term,
            "matched_phrase": s.matched_phrase,
            "question": s.question,
            "candidates": s.candidates,
            "default_recommendation": s.candidates[0] if s.candidates else None,
        }
        for s in signals
    ]
    return QuerySlotProfile(
        decision="ambiguous" if signals else "ready",
        metric_slot_resolved=not any(s.term in {"销售额", "好评", "配送时长", "热销", "复购", "大客户"} for s in signals),
        time_window_resolved=bool(_TIME_EXPR.search(combined)) and not any(s.term in {"最近", "增长"} for s in signals),
        grain_specified=bool(_GRAIN_EXPR.search(combined)),
        unresolved_terms=[s.term for s in signals],
        clarification_cards=cards,
    )
