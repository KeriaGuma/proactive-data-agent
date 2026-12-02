"""Phase 3 tests: QuerySlotProfile, zero-LLM-token OOD refusal gate, and no false asks on clear prompts."""
from __future__ import annotations

from pathlib import Path

from chatbi.contracts import Status
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.models import ScriptedModel
from chatbi.observability import METRICS
from chatbi.orchestration.ambiguity import assess_query_uncertainty
from chatbi.orchestration.runtime import Runtime
from chatbi.orchestration.tools import Tools


def test_query_slot_profile_three_way_classification():
    cat = Catalog()
    amb_terms = cat.data.get("ambiguous_terms", [])
    supported = [m["id"] for m in cat.data.get("metrics", [])]

    # 1. Clear query -> ready (zero false asks)
    p_clear = assess_query_uncertainty(
        "统计2018年7月各买家州的GMV成交额，返回 buyer_state, gmv 两列",
        amb_terms,
        supported_metrics=supported,
    )
    assert p_clear.decision == "ready"
    assert p_clear.unresolved_terms == []

    # 2. Ambiguous query -> structured clarification cards with default recommendations
    p_amb = assess_query_uncertainty(
        "最近销售额增长怎么样",
        amb_terms,
        supported_metrics=supported,
    )
    assert p_amb.decision == "ambiguous"
    assert "销售额" in p_amb.unresolved_terms
    assert len(p_amb.clarification_cards) >= 2
    assert p_amb.clarification_cards[0]["term"] in p_amb.unresolved_terms

    # 3. Out-of-domain query -> deterministic refusal with nearest supported metrics
    p_ood = assess_query_uncertainty(
        "帮我查一下2018年7月各品类的毛利率和广告ROI",
        amb_terms,
        supported_metrics=supported,
    )
    assert p_ood.decision == "out_of_domain"
    assert p_ood.ood_reason is not None
    assert "gmv" in p_ood.nearest_supported_metrics


def test_runtime_ood_zero_token_refusal(tmp_path: Path, sample_warehouse: Path):
    """Verify OOD queries are refused deterministically with 0 LLM calls and emit ood_refused."""
    METRICS.reset()
    called = {"count": 0}

    class FailIfCalledModel(ScriptedModel):
        def complete(self, messages, tools, max_tokens, timeout):
            called["count"] += 1
            raise AssertionError("LLM should never be called for deterministic OOD refusal")

    store = Store(tmp_path / "ood.sqlite")
    db = Database(sample_warehouse)
    cat = Catalog()
    events = []
    tools = Tools(db, cat, store)
    rt = Runtime(
        FailIfCalledModel([]),
        tools,
        store,
        context_mode="none",
        ambiguity_gate=True,
        on_event=lambda ev: events.append(ev.event),
    )

    state = rt.turn("sess_ood", "请统计2018年各州的毛利率和净利润")
    assert state.status == Status.COMPLETED
    assert called["count"] == 0
    assert state.tokens == 0
    assert state.final is not None
    assert state.final["refused"] is True
    assert state.final["reason"] == "out_of_domain"
    assert "ood_refused" in events
    assert "chatbi_guardrail_rejections_total" in METRICS.render_prometheus()
