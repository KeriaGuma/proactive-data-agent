"""State-driven pre-query ambiguity detector balancing clarification recall against false asks."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Enterprise rules R3 (valid orders) and R6 (buyer state) explicitly supply defaults.
CATALOG_DEFAULT_TERMS = {"订单数", "地区"}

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
