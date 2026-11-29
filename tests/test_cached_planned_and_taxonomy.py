from __future__ import annotations

import json
from pathlib import Path

from chatbi.contracts import State, Table
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog, PROJECT_ROOT
from chatbi.models import ScriptedModel
from chatbi.orchestration.runtime import Limits, Runtime
from chatbi.orchestration.tools import Tools
from chatbi_eval.judge import classify_failure, compare, compare_superset


def _make_runtime(tmp_path: Path, db_path: Path, policy: str = "cached_planned", actions=None):
    db = Database(str(db_path))
    catalog = Catalog()
    store = Store(tmp_path / f"{policy}.sqlite")
    docs = PROJECT_ROOT / "assets/knowledge"
    tools = Tools(db, catalog, store, knowledge_dir=docs, policy=policy)
    model = ScriptedModel(actions or [("ask_user", {"term": "销售额", "question": "请问销售额指GMV还是商品金额？"})])
    return Runtime(model, tools, store, limits=Limits(), context_mode="full", ambiguity_gate=False), tools, store


def test_cached_planned_static_prefix_and_fixed_schemas(tmp_path, sample_warehouse):
    rt, tools, _ = _make_runtime(tmp_path, sample_warehouse, policy="cached_planned")
    s1 = rt.turn("sess-a", "2018年7月订单量是多少？返回一列：orders。")
    s2 = rt.turn("sess-b", "按买家州统计2018年8月GMV前5名。")

    assert s1.messages[0] == s2.messages[0]
    assert s1.messages[1] == s2.messages[1]
    assert s1.messages[1]["content"].startswith("企业静态上下文：\n")
    assert "2018-09-01" in s1.messages[0]["content"]
    assert "supporting_evidence" in s1.messages[0]["content"]

    st_a = State(session_id="q1", question="2018年7月订单量是多少？")
    st_b = State(session_id="q2", question="比较2018年7月与8月GMV变化", artifacts=["query_1", "planned_comparison_2"])
    assert tools.schemas(None, state=st_a) == tools.schemas(None, state=st_b)


def test_cached_planned_budget_compaction_and_supporting_evidence(tmp_path, sample_warehouse):
    # 1. Effective uncached token budget
    rt, _, store = _make_runtime(tmp_path / "b", sample_warehouse, policy="cached_planned")
    st = State(session_id="eff", question="test", tokens=65000)
    st.workflow_data["effective_tokens"] = 1800
    assert rt._budget_tokens(st) == 1800
    assert rt._budget_tokens(st) < rt.limits.tokens

    # 2. Step-6 microcompaction
    st.messages = [
        {"role": "system", "content": rt.system_prompt()},
        {"role": "user", "content": "企业静态上下文：\n{}"},
        {"role": "user", "content": "复杂问题"},
    ]
    st.workflow_data["prefix_messages"] = 3
    for i in range(6):
        st.messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "execute_sql", "arguments": "{}"}}]})
        st.messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps({"error": f"err_{i}"})})
    st.steps = 4
    n_before = len(st.messages)
    rt._maybe_compact_turn(st)
    assert len(st.messages) == n_before
    st.steps = 6
    rt._maybe_compact_turn(st)
    assert len(st.messages) == 3 + 1 + 4
    assert st.messages[3]["content"].startswith("本轮前序步骤压缩摘要：")

    # 3. Supporting evidence preserves omitted denominator columns
    q = "2018年订单取消率是多少？"
    actions = [
        ("execute_sql", {
            "sql": "SELECT AVG(CAST(order_status = 'canceled' AS INTEGER)) AS cancel_rate, COUNT(*) AS total_orders FROM orders",
            "output": {"columns": [{"name": "cancel_rate"}], "order_by": [], "limit": None, "evidence": q},
        }),
        ("finalize_analysis", {"artifact": "$last", "note": "分层展示"}),
    ]
    rt2, _, _ = _make_runtime(tmp_path / "s", sample_warehouse, policy="cached_planned", actions=actions)
    done = rt2.turn("sup-ev", q)
    assert done.status == "completed"
    assert done.final["columns"] == ["cancel_rate"]
    sup = done.final["supporting_evidence"]
    assert sup["omitted_columns"] == ["total_orders"]
    assert sup["preview_columns"] == ["cancel_rate", "total_orders"]


def test_superset_diagnostic_does_not_alter_strict_compare():
    expected = Table(columns=["cancel_rate"], rows=[[0.005834]], complete=True)
    actual = Table(columns=["取消率", "订单总数", "取消订单数"], rows=[[0.005834, 54011, 315]], complete=True)
    strict = compare(actual, expected, ordered=False, column_mode="values")
    assert strict["passed"] is False and strict["reason"] == "columns"
    sup = compare_superset(actual, expected, ordered=False)
    assert sup["superset_matched"] is True
    assert sup["extra_columns"] == ["订单总数", "取消订单数"]
    assert classify_failure(strict, sup) == "extra_supporting_columns"
