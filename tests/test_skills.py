"""Tests for Executable Analytical Skills (SOP) extraction, zero-LLM replay, and live RLS enforcement."""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from chatbi.api.app import create_app
from chatbi.contracts import AnalysisGoal, Period
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.models import Reply, ScriptedModel
from chatbi.orchestration.investigation import InvestigationRuntime
from chatbi.orchestration.skills import SkillRunParams, execute_skill, extract_skill_from_session
from chatbi.orchestration.tools import Tools


def test_metric_skill_save_and_zero_llm_replay_with_live_rls(sample_warehouse: str, tmp_path: Path):
    calls = 0

    def make_model():
        nonlocal calls
        calls += 1
        return ScriptedModel(
            [
                ("execute_sql", {"plan": {"metric": "item_sales", "start": "2018-06-01", "end": "2018-08-01"}}),
                ("finalize_analysis", {"artifact": "$last"}),
            ]
        )

    app = create_app(
        database_path=sample_warehouse,
        state_db_path=str(tmp_path / "skills.sqlite"),
        model_factory=make_model,
    )
    client = TestClient(app)

    # 1. Complete an initial HQ query session
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        headers={"X-Tenant-Principal": "hq_analyst"},
        json={"session_id": "s_hq", "message": "2018年6月至7月有效订单的商品金额是多少？返回一列：item_sales"},
    ) as resp:
        assert resp.status_code == 200
        "".join(resp.iter_text())
    assert calls == 1

    # 2. Save the completed session as a reusable Analytical Skill
    saved = client.post(
        "/api/v1/skills",
        headers={"X-Tenant-Principal": "hq_analyst"},
        json={"session_id": "s_hq", "name": "双月商品销售额复盘", "description": "标准商品额查询"},
    )
    assert saved.status_code == 200
    skill = saved.json()["skill"]
    assert skill["kind"] == "metric_plan"

    # 3. Replay as HQ with date override (July only: SP 300 + MG 80 = 380.00) -> ZERO LLM calls!
    rep_hq = client.post(
        f"/api/v1/skills/{skill['id']}/run",
        headers={"X-Tenant-Principal": "hq_analyst"},
        json={"start": "2018-07-01", "end": "2018-08-01"},
    )
    assert rep_hq.status_code == 200
    assert rep_hq.json()["llm_calls"] == 0
    assert Decimal(str(rep_hq.json()["result"]["preview"][0][0])) == Decimal("380.00")
    assert calls == 1  # Model factory was NEVER called during skill replay!

    # 4. Replay the exact same Skill as SP-only branch manager -> live AST RLS restricts to SP 300.00!
    rep_sp = client.post(
        f"/api/v1/skills/{skill['id']}/run",
        headers={"X-Tenant-Principal": "sp_manager"},
        json={"start": "2018-07-01", "end": "2018-08-01"},
    )
    assert rep_sp.status_code == 200
    assert rep_sp.json()["llm_calls"] == 0
    assert Decimal(str(rep_sp.json()["result"]["preview"][0][0])) == Decimal("300.00")


def test_investigation_sop_skill_replays_orthogonal_drilldown_deterministically(sample_warehouse: str, tmp_path: Path):
    cat = Catalog()
    store = Store(tmp_path / "inv_skill.sqlite")
    tools = Tools(Database(sample_warehouse, rls_policies=cat.rls_policies), cat, store)
    goal = AnalysisGoal(
        metric="item_sales",
        before=Period(start="2018-06-01", end="2018-07-01"),
        after=Period(start="2018-07-01", end="2018-08-01"),
        mode="investigate",
    )

    class TwoStepInvModel:
        def __init__(self):
            self.n = 0

        def complete(self, messages, tools_schema, max_tokens, timeout):
            self.n += 1
            if self.n == 1:
                act = ("analyze_overview", {})
            elif self.n == 2:
                act = ("analyze_dimension", {"dimension": "category"})
            elif self.n == 3:
                cid = json.loads(messages[-1]["content"])["artifact"]
                act = ("analyze_dimension", {"dimension": "seller_state", "parent_artifact": cid, "focus_key": "beleza_saude"})
            else:
                act = ("finish_investigation", {"stop_reason": "sufficient_evidence"})
            return Reply(
                message={"role": "assistant", "content": None, "tool_calls": [{"id": f"k{self.n}", "type": "function", "function": {"name": act[0], "arguments": json.dumps(act[1])}}]},
                tokens=20,
                usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            )

    InvestigationRuntime(TwoStepInvModel(), tools, store, goal).turn("inv_sess", "分析6月到7月商品金额变化")
    skill = extract_skill_from_session(store, "inv_sess", name="月度商品额异动SOP")
    assert skill["kind"] == "investigation_sop"
    assert len(skill["blueprint"]["drilldown_steps"]) == 2

    replayed = execute_skill(skill, SkillRunParams(), tools, store)
    assert replayed["llm_calls"] == 0
    rep = replayed["result"]["report"]
    assert Decimal(str(rep["overview"]["deltas"]["value"])) == Decimal("30.00")
    assert len(rep["dimension_breakdowns"]) == 2
    assert max(d["depth"] for d in rep["dimension_breakdowns"]) == 2
