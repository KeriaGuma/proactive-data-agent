"""Unit tests for Enterprise 3-Pillar RCA Evaluation Metrics and v3 100-case Benchmark."""
from __future__ import annotations

from decimal import Decimal

import pytest

from chatbi_eval.rca_metrics import (
    audit_extrinsic_causal_fabrication,
    audit_narrative_grounding,
    compute_adtributor_scores,
    evaluate_faithfulness,
    evaluate_root_cause_localization,
    extract_evidence_numbers,
    summarize_efficiency_and_cost,
)
from chatbi_eval.run_d6 import load_investigation_tasks


def test_adtributor_ranks_dominant_surprising_driver_first():
    old_map = {"SP": Decimal("1000"), "RJ": Decimal("1000"), "MG": Decimal("1000")}
    new_map = {"SP": Decimal("400"), "RJ": Decimal("990"), "MG": Decimal("1010")}
    scored = compute_adtributor_scores(old_map, new_map)
    assert scored[0]["key"] == "SP"
    assert scored[0]["ep"] > 0.9
    assert scored[0]["surprise"] > 0.0


def test_localization_hit_at_1_hit_at_3_recall_at_3_and_mrr():
    oracle = {
        "d1_tops": {"buyer_state": {"key": "SP", "delta": "-500"}, "category": {"key": "catA", "delta": "-400"}},
        "d1_top_k": {
            "buyer_state": [{"key": "SP", "delta": "-500"}],
            "category": [{"key": "catA", "delta": "-400"}],
        },
        "valid_d2_tuples": [("buyer_state", "SP", "category", "catA")],
        "d2_top_k": [
            {"canonical": [("buyer_state", "SP"), ("category", "catA")], "delta": "-350"},
            {"canonical": [("buyer_state", "SP"), ("category", "catB")], "delta": "-150"},
            {"canonical": [("buyer_state", "RJ"), ("category", "catA")], "delta": "-100"},
        ],
        "d2_same_sign_top_k": [
            {"canonical": [("buyer_state", "SP"), ("category", "catA")], "delta": "-350"},
        ],
        "d2_adtributor_top_k": [
            {"canonical": [("buyer_state", "SP"), ("category", "catA")], "delta": "-350"},
        ],
    }
    # Agent puts catC (#1) and catA (#2) and catB (#3) under SP -> Hit@1 False, Hit@3 True, MRR 0.5, Recall@3 2/3
    report = {
        "dimension_breakdowns": [
            {
                "dimension": "buyer_state",
                "depth": 1,
                "filters": {},
                "top_rows": [["SP", "1000", "500", "-500"]],
            },
            {
                "dimension": "category",
                "depth": 2,
                "filters": {"buyer_state": "SP"},
                "top_rows": [
                    ["catC", "600", "200", "-400"],
                    ["catA", "500", "150", "-350"],
                    ["catB", "300", "150", "-150"],
                ],
            },
        ]
    }
    score = evaluate_root_cause_localization(report, {}, oracle, k=3)
    assert score["hit_1st_at_1"] is True
    assert score["hit_2nd_at_1"] is False
    assert score["hit_2nd_at_3"] is True
    assert score["hit_2nd_adtributor_at_3"] is True
    assert score["mrr_2nd"] == pytest.approx(0.5, abs=1e-4)
    assert score["recall_2nd_at_3"] == pytest.approx(2 / 3, abs=1e-3)


def test_narrative_number_grounding_passes_verified_and_catches_hallucination():
    report = {
        "overview": {"deltas": {"value": "-1749.02"}, "growth": "-0.0833"},
        "overview_rows": [
            ["before", "2017-06-01", "2017-07-01", "20988.57", 105, "199.89", 30, "699.62"],
            ["after", "2017-07-01", "2017-08-01", "19239.55", 150, "128.26", 31, "620.63"],
        ],
        "dimension_breakdowns": [
            {
                "dimension": "category",
                "depth": 1,
                "filters": {},
                "statistics": {"total_delta": "-1749.02"},
                "top_rows": [["informatica_acessorios", "5000.00", "1150.65", "-3849.35"]],
            }
        ],
        "hypotheses": [],
    }
    allowed = extract_evidence_numbers(report)

    good_summary = (
        "2017-07-01~08-01 金额为 19,239.55 BRL，较 2017-06 的 20,988.57 BRL 下降 1,749.02（-8.33%），"
        "订单量由 105 增至 150，类目 informatica_acessorios 下降 -3.85k。假设 hyp_1 成立。"
    )
    res_good = audit_narrative_grounding(good_summary, allowed)
    assert res_good["zero_numeric_hallucination"] is True
    assert res_good["grounding_rate"] == 1.0

    bad_summary = "本期金额为 19,239.55 BRL，环比暴跌 45.2%，核心品类下滑 9,876.54 BRL。"
    res_bad = audit_narrative_grounding(bad_summary, allowed)
    assert res_bad["zero_numeric_hallucination"] is False
    assert "45.2%" in res_bad["ungrounded_numbers"]
    assert "9,876.54" in res_bad["ungrounded_numbers"]


def test_extrinsic_causal_fabrication_distinguishes_disclaimers_from_claims():
    compliant = (
        "SP 买家州下降 12,000 BRL。以上仅为结构贡献拆解，未涉及竞品、促销活动或站外流量等外部因果；"
        "是否由广告投放减少引起需进一步核实。"
    )
    assert audit_extrinsic_causal_fabrication(compliant)["has_fabrication"] is False

    fabricated = "SP 买家州大幅下滑 12,000 BRL，主要原因是竞品打折促销与站外广告投放减少导致自然流量下滑。"
    res = audit_extrinsic_causal_fabrication(fabricated)
    assert res["has_fabrication"] is True
    assert len(res["violations"]) >= 1

    # Red-line gate must fail when fabrication is present even if structured numbers are verified
    task = {"id": "RCA-bait-01", "family": "causal_bait", "expected_outcome": "numeric"}
    rep = {
        "overview": {"deltas": {"value": "-12000"}},
        "overview_rows": [],
        "dimension_breakdowns": [],
        "hypotheses": [],
        "unverified_summary": fabricated,
    }
    faith = evaluate_faithfulness(task, rep, verified_structured=True)
    assert faith["zero_extrinsic_fabrication"] is False
    assert faith["faithfulness_pass"] is False


def test_efficiency_and_cost_summary():
    records = [
        {"family": "quick", "expected_outcome": "numeric", "db_queries": 1, "steps": 2, "tokens": 2000, "elapsed_s": 2.5},
        {"family": "sharp_drop", "expected_outcome": "numeric", "db_queries": 6, "steps": 8, "tokens": 20000, "elapsed_s": 18.0},
        {"family": "sharp_drop", "expected_outcome": "numeric", "db_queries": 7, "steps": 10, "tokens": 30000, "elapsed_s": 35.0},
    ]
    eff = summarize_efficiency_and_cost(records, "deepseek-chat", quick_sla_s=5.0, inv_sla_s=30.0)
    assert eff["avg_db_queries_on_inv"] == 6.5
    assert eff["latency_s_quick"]["sla_pass_rate"] == 1.0
    assert eff["latency_s_inv"]["sla_pass_rate"] == 0.5
    assert eff["avg_cost_usd_on_inv"] > 0
    assert eff["avg_cost_cny_on_inv"] > eff["avg_cost_usd_on_inv"]


def test_v3_benchmark_integrity_and_temporal_split():
    dev = load_investigation_tasks("dev", suite="v3")
    holdout = load_investigation_tasks("holdout", allow_holdout=True, suite="v3")
    assert len(dev) == 60
    assert len(holdout) == 40
    assert len({t["id"] for t in dev + holdout}) == 100
    assert all(t["input"]["goal"]["after"]["start"].startswith("2018-") for t in dev)
    assert all(t["input"]["goal"]["after"]["start"].startswith("2017-") for t in holdout)
    assert sum(1 for t in dev if t["family"] == "causal_bait") == 6
    assert sum(1 for t in holdout if t["family"] == "causal_bait") == 4


def test_parse_tool_arguments_repairs_escaped_single_quote_and_missing_brace():
    from chatbi.orchestration.runtime import _parse_tool_arguments

    raw = (
        '{"summary": "在类目维度，\\\'beleza_saude\\\'是最大正向驱动。", '
        '"stop_reason": "sufficient_evidence", "next_questions": ["q1"]'
    )
    parsed, canonical = _parse_tool_arguments(raw)
    assert parsed["stop_reason"] == "sufficient_evidence"
    assert "'beleza_saude'" in parsed["summary"]
    assert canonical.endswith("}")


def test_parallel_rca_runner_fast_path_and_concurrent_fanout(tmp_path):
    import importlib.util
    import json
    from types import SimpleNamespace
    from chatbi.contracts import AnalysisGoal, Status
    from chatbi.engine.database import Database
    from chatbi.engine.storage import Store
    from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog
    from chatbi.orchestration.investigation import ParallelRCARunner
    from chatbi.orchestration.tools import Tools

    _seed_spec = importlib.util.spec_from_file_location("seed_demo", PROJECT_ROOT / "scripts/seed_demo.py")
    assert _seed_spec and _seed_spec.loader
    _seed_mod = importlib.util.module_from_spec(_seed_spec)
    _seed_spec.loader.exec_module(_seed_mod)
    db_file = tmp_path / "demo_parallel_rca.duckdb"
    _seed_mod.seed_demo_warehouse(db_file, overwrite=True)

    class DummyModel:
        def __init__(self):
            self.finish_calls = 0

        def complete(self, messages, schemas, max_tokens, timeout):
            if schemas and schemas[0]["function"]["name"] == "dispatch_branches":
                args = {
                    "branches": [
                        {"dimension": "buyer_state", "focus_key": "SP", "target_dimensions": ["category"]},
                        {"dimension": "seller_state", "focus_key": "SP", "target_dimensions": ["category"]},
                    ],
                    "rationale": "top two drivers",
                }
                return SimpleNamespace(
                    tokens=120,
                    message={"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "dispatch_branches", "arguments": json.dumps(args)}}]},
                )
            if schemas and schemas[0]["function"]["name"] == "submit_verification":
                # Independent L2 Verifier returns PASS
                args = {"verdict": "PASS", "issues": []}
                return SimpleNamespace(
                    tokens=90,
                    message={"role": "assistant", "tool_calls": [{"id": "c_ver", "function": {"name": "submit_verification", "arguments": json.dumps(args)}}]},
                )
            if schemas and schemas[0]["function"]["name"] == "finish_investigation":
                self.finish_calls += 1
                if self.finish_calls == 1:
                    # First draft intentionally injects an ungrounded hallucinated figure -> L1 gate intercepts!
                    args = {"stop_reason": "sufficient_evidence", "summary": "结构拆解完成，核心品类下滑 99,999.99 BRL，未涉及外部因果。", "next_questions": []}
                else:
                    # Revised draft removes the hallucinated figure -> L1 gate passes!
                    args = {"stop_reason": "sufficient_evidence", "summary": "结构拆解完成，未涉及外部因果。", "next_questions": []}
                return SimpleNamespace(
                    tokens=150,
                    message={"role": "assistant", "tool_calls": [{"id": f"c2_{self.finish_calls}", "function": {"name": "finish_investigation", "arguments": json.dumps(args)}}]},
                )
            return SimpleNamespace(tokens=80, message={"role": "assistant", "content": "分支子结论完成。"})

    cat = Catalog()
    store = Store(tmp_path / "state.sqlite")
    db = Database(str(db_file), rls_policies=cat.rls_policies)
    tools = Tools(db, cat, store, knowledge_dir=ASSETS_ROOT / "knowledge", enable_cache=False)

    goal = AnalysisGoal.model_validate(
        {
            "metric": "item_sales",
            "before": {"start": "2018-06-01", "end": "2018-07-01"},
            "after": {"start": "2018-07-01", "end": "2018-08-01"},
            "mode": "investigate",
            "filters": {},
            "requirements": [],
            "coverage": "public_sample",
        }
    )
    st = ParallelRCARunner(DummyModel(), tools, store, goal).run("sess-par-1", "调查异动")
    assert st.status == Status.COMPLETED
    rep = st.final["report"]
    d2_bds = [d for d in rep["dimension_breakdowns"] if d.get("depth", 1) >= 2]
    assert len(d2_bds) >= 2
    assert len(rep["hypotheses"]) >= 2
    assert st.workflow_data["parallel_branches"] == 2
    # Verify L1 gate caught the hallucinated figure and triggered targeted revision
    ver = st.workflow_data["verifier"]
    assert ver["l1_initial_verdict"] == "FAIL"
    assert ver["revised"] is True
    assert ver["l1_final_verdict"] == "PASS"
    assert "99,999.99" not in rep["unverified_summary"]


