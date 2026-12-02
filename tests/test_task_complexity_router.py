"""Tests for zero-token Task-Level Complexity Router and Layer-3 Clean-Slate Retry Escalation."""
from __future__ import annotations

from pathlib import Path

from chatbi.contracts import Status
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.models import Reply, ScriptedModel
from chatbi.orchestration.router import AdaptiveOrchestrator, estimate_query_complexity, route_query
from chatbi.orchestration.tools import Tools


def test_zero_token_complexity_classifier():
    cat = Catalog()

    # 1. Standard single-period compiled query -> standard (plus)
    q_simple = "2018 年 7 月各买家州的有效订单 GMV 是多少"
    c_simple = estimate_query_complexity(
        q_simple,
        decision=route_query(q_simple),
        catalog=cat,
        retrieved_tables=["orders", "order_items", "customers"],
    )
    assert c_simple.tier == "standard"
    assert c_simple.recommended_model_tier == "plus"

    # 2. Pareto / window query -> complex (max)
    q_pareto = "2018 年把卖家按 GMV 从高到低累加，累计 GMV 首次达到全部 GMV 80% 需要多少个卖家"
    c_pareto = estimate_query_complexity(
        q_pareto,
        decision=route_query(q_pareto),
        catalog=cat,
        retrieved_tables=["orders", "order_items", "sellers"],
    )
    assert c_pareto.tier == "complex"
    assert c_pareto.recommended_model_tier == "max"

    # 3. Deep root-cause investigation -> complex (max)
    q_inv = "2018 年 8 月相比 2018 年 7 月 GMV 为什么下降？请做异动归因分析"
    dec_inv = route_query(q_inv)
    assert dec_inv.route == "deep_investigation"
    c_inv = estimate_query_complexity(q_inv, decision=dec_inv, catalog=cat)
    assert c_inv.tier == "complex"
    assert c_inv.recommended_model_tier == "max"


def test_layer2_semantic_score_and_configurable_threshold():
    cat = Catalog()

    class StubScorer:
        def __init__(self, score_str: str):
            self.score_str = score_str

        def complete(self, messages, tools, max_tokens, timeout) -> Reply:
            return Reply(message={"role": "assistant", "content": self.score_str}, tokens=5)

    q = "统计各州近两个月客单价变化"
    dec = route_query(q)
    # Same query scored 3/5: routed to max when threshold=3, routed to plus when threshold=4
    c_strict = estimate_query_complexity(q, decision=dec, catalog=cat, classifier_model=StubScorer("3"), router_threshold=3)
    assert c_strict.semantic_level == 3
    assert c_strict.recommended_model_tier == "max"

    c_balanced = estimate_query_complexity(q, decision=dec, catalog=cat, classifier_model=StubScorer("3"), router_threshold=4)
    assert c_balanced.semantic_level == 3
    assert c_balanced.recommended_model_tier == "plus"


def test_clean_slate_retry_escalation_on_standard_failure(tmp_path: Path, sample_warehouse: Path):
    """When standard tier (plus) fails on an edge case, AdaptiveOrchestrator retries cleanly on strong_model (max)."""
    plan = {"metric": "gmv", "start": "2018-01-01", "end": "2018-09-01"}

    class FailingStandardModel(ScriptedModel):
        def complete(self, messages, tools, max_tokens, timeout):
            raise RuntimeError("simulated standard tier failure")

    strong = ScriptedModel([
        ("execute_sql", {"plan": plan}),
        ("finalize_analysis", {"artifact": "$last"}),
    ])

    store = Store(tmp_path / "escalate.sqlite")
    db = Database(sample_warehouse)
    cat = Catalog()
    events = []
    tools = Tools(db, cat, store, on_event=lambda ev: events.append(ev.event))
    orch = AdaptiveOrchestrator(
        FailingStandardModel([]),
        tools,
        store,
        strong_model=strong,
        context_mode="none",
        on_event=lambda ev: events.append(ev.event),
    )

    state = orch.handle("sess_esc", "统计 2018 年有效订单 GMV")
    assert state.status == Status.COMPLETED
    assert state.final is not None
    assert "model_fallback" in events
    assert "escalated_from_run" in state.workflow_data
