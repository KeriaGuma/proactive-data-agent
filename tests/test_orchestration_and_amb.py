"""Orchestration tests: Ambiguity Gate, ReAct/Workflow clarify-resume, Adaptive Router, and D6 Investigation arms."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import AnalysisGoal, Period, Status
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.models import ScriptedModel
from chatbi.orchestration.ambiguity import detect_unresolved_ambiguities
from chatbi.orchestration.investigation import (
    FixedDrilldownRunner,
    InvestigationRuntime,
    QuerySummarizeRunner,
)
from chatbi.orchestration.router import AdaptiveOrchestrator, route_query
from chatbi.orchestration.runtime import Runtime
from chatbi.orchestration.tools import Tools


def test_ambiguity_gate_catches_unresolved_slots_without_overasking_clear_prompts():
    cat = Catalog()
    terms = cat.data["ambiguous_terms"]

    # Ambiguous prompt -> flags both 销售额 and 最近
    amb_hits = detect_unresolved_ambiguities("最近卖了多少钱？", terms)
    assert {h.term for h in amb_hits} == {"销售额", "最近"}

    # Clear prompt with explicit metric/dates/output columns -> zero false asks!
    clear_hits = detect_unresolved_ambiguities("2018 年 8 月 2 日至 8 月 31 日（最近 30 天），有效订单的 GMV 是多少？返回一列：gmv。", terms)
    assert clear_hits == []

    # Default R3/R6 terms (订单数, 地区) -> skipped without unnecessary asks
    default_hits = detect_unresolved_ambiguities("2018年6月各地区一共有多少单？", terms)
    assert default_hits == []


def test_react_runtime_clarify_resume_and_output_alias_delivery(sample_warehouse: str, tmp_path: Path):
    cat = Catalog()
    store = Store(tmp_path / "state.sqlite")
    db = Database(sample_warehouse, rls_policies=cat.rls_policies)
    retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge", store=store)
    tools = Tools(db, cat, store, knowledge_dir=ASSETS_ROOT / "knowledge", retriever=retriever)

    model = ScriptedModel(
        [
            ("ask_user", {"term": "销售额", "question": "请问销售额按 GMV（含运费）还是商品金额（不含运费）统计？"}),
            (
                "execute_sql",
                {
                    "plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-07-01", "dimensions": ["buyer_state"]},
                    "output": {
                        "columns": [{"name": "customer_state", "source": "buyer_state"}, {"name": "sales", "source": "item_sales"}],
                        "order_by": [{"column": "sales", "descending": True}],
                        "evidence": "2018年6月各州销售额",
                    },
                },
            ),
            ("finalize_analysis", {"artifact": "$last"}),
        ]
    )
    rt = Runtime(model, tools, store)
    s1 = rt.turn("sess_amb", "2018年6月各州销售额")
    assert s1.status == Status.WAITING
    assert s1.pending["term"] == "销售额"

    s2 = rt.turn("sess_amb", "按不含运费的商品金额算", clarification_id=s1.pending["id"])
    assert s2.status == Status.COMPLETED
    delivered = store.get("sess_amb", s2.final["artifact"])
    assert delivered["table"]["columns"] == ["customer_state", "sales"]
    # June: RJ=200.00, SP=150.00 ordered DESC
    assert delivered["table"]["rows"][0][0] == "RJ"
    assert Decimal(str(delivered["table"]["rows"][0][1])) == Decimal("200.00")


def test_adaptive_router_and_d6_three_investigation_arms(sample_warehouse: str, tmp_path: Path):
    decision = route_query("请调查 2018年6月相比7月 不含运费商品金额为什么增长？")
    assert decision.route == "deep_investigation"
    assert decision.goal is not None
    assert decision.goal.metric == "item_sales"

    cat = Catalog()
    goal = AnalysisGoal(
        metric="item_sales",
        before=Period(start="2018-06-01", end="2018-07-01"),
        after=Period(start="2018-07-01", end="2018-08-01"),
        mode="investigate",
    )

    # Arm 1: QuerySummarizeRunner (1 overview, 0 dimension breakdowns)
    st1 = Store(tmp_path / "arm1.sqlite")
    t1 = Tools(Database(sample_warehouse, rls_policies=cat.rls_policies), cat, st1, enable_cache=False)
    m1 = ScriptedModel([("finish_investigation", {"stop_reason": "sufficient_evidence", "summary": "总体增长"})])
    res1 = QuerySummarizeRunner(m1, t1, st1, goal).run("d6_arm1")
    assert res1.status == Status.COMPLETED
    assert len(res1.final["report"]["dimension_breakdowns"]) == 0

    # Arm 2: FixedDrilldownRunner (scans all 3 top-level dimensions mechanically, max depth = 1)
    st2 = Store(tmp_path / "arm2.sqlite")
    t2 = Tools(Database(sample_warehouse, rls_policies=cat.rls_policies), cat, st2, enable_cache=False)
    m2 = ScriptedModel([("finish_investigation", {"stop_reason": "sufficient_evidence"})])
    res2 = FixedDrilldownRunner(m2, t2, st2, goal).run("d6_arm2")
    assert res2.status == Status.COMPLETED
    assert len(res2.final["report"]["dimension_breakdowns"]) == 3
    assert max(d["depth"] for d in res2.final["report"]["dimension_breakdowns"]) == 1

    # Arm 3: Autonomous InvestigationRuntime (tests hypothesis + drills orthogonal depth-2 category -> seller_state!)
    st3 = Store(tmp_path / "arm3.sqlite")
    retriever = HybridRetriever(cat, knowledge_dir=ASSETS_ROOT / "knowledge", store=st3)
    t3 = Tools(Database(sample_warehouse, rls_policies=cat.rls_policies), cat, st3, retriever=retriever, enable_cache=False)

    # Custom scripted sequence resolving dynamic dimension artifact ID for depth-2 subgroup drilldown
    class SubgroupScriptedModel:
        def __init__(self):
            self.step = 0

        def complete(self, messages, tools, max_tokens, timeout):
            import json
            from chatbi.models import Reply
            self.step += 1
            if self.step == 1:
                call = ("analyze_overview", {})
            elif self.step == 2:
                call = ("register_hypothesis", {"kind": "value_change", "direction": "increase"})
            elif self.step == 3:
                ov_id = json.loads(messages[-3]["content"])["artifact"]
                call = ("test_hypothesis", {"hypothesis_id": "hyp_1", "artifact": ov_id})
            elif self.step == 4:
                call = ("analyze_dimension", {"dimension": "category"})
            elif self.step == 5:
                cat_id = json.loads(messages[-1]["content"])["artifact"]
                call = ("analyze_dimension", {"dimension": "seller_state", "parent_artifact": cat_id, "focus_key": "beleza_saude"})
            else:
                call = ("finish_investigation", {"stop_reason": "sufficient_evidence", "next_questions": ["核实美妆类目7月新上架商品"]})
            return Reply(
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": f"c_{self.step}", "type": "function", "function": {"name": call[0], "arguments": json.dumps(call[1])}}],
                },
                tokens=50,
                usage={"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
            )

    orch = AdaptiveOrchestrator(SubgroupScriptedModel(), t3, st3)
    res3 = orch.handle("d6_arm3", "调查 2018年6月相比7月 商品金额变化原因", goal=goal)
    assert res3.status == Status.COMPLETED
    rep3 = res3.final["report"]
    # June item_sales = 350, July = 380 -> delta = +30 -> hypothesis supported!
    assert Decimal(str(rep3["overview"]["deltas"]["value"])) == Decimal("30.00")
    assert rep3["hypotheses"][0]["status"] == "supported"
    assert max(d["depth"] for d in rep3["dimension_breakdowns"]) == 2
