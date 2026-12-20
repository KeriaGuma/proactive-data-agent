"""Executable Analytical Skills (SOP) distilled from verified sessions for zero-LLM parameterized replay."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from chatbi.contracts import AnalysisGoal, ComparisonPlan, OutputPlan, Period, Plan, State, Status, Strict, uid
from chatbi.engine.storage import Store
from chatbi.orchestration.investigation import AnalyzeDimension, InvestigationTools
from chatbi.orchestration.tools import Tools


class SkillRunParams(Strict):
    """Runtime period overrides when replaying a saved Analytical Skill."""
    start: str | None = None
    end: str | None = None
    before: Period | None = None
    after: Period | None = None
    filters: dict[str, str] = Field(default_factory=dict, max_length=8)


def extract_skill_from_session(
    store: Store,
    session_id: str,
    *,
    name: str,
    description: str = "",
    owner: str = "local_analyst",
) -> dict:
    """Distill a completed query, comparison, or investigation session into a reusable deterministic SOP."""
    state = store.load(session_id)
    if state is None or state.status != Status.COMPLETED or not state.final:
        raise ValueError("skill_extract: 只能从已成功完成的分析会话固化 Skill")

    final = state.final
    kind: Literal["metric_plan", "comparison_plan", "investigation_sop"]
    blueprint: dict

    if final.get("kind") == "investigation_report":
        report = final["report"]
        dims = [
            {"dimension": d["dimension"], "depth": d.get("depth", 1), "filters": d.get("filters", {})}
            for d in report.get("dimension_breakdowns", [])
        ]
        kind = "investigation_sop"
        blueprint = {
            "goal": report["goal"],
            "drilldown_steps": dims,
            "source_question": state.question,
        }
    else:
        plan_meta = final.get("plan") or {}
        if "comparison" in plan_meta:
            kind = "comparison_plan"
            comp_bp = dict(plan_meta["comparison"])
            preset = (plan_meta.get("time_resolution") or {}).get("preset")
            if preset:
                comp_bp["time_preset"] = preset
                comp_bp["before"] = None
                comp_bp["after"] = None
            blueprint = {
                "comparison": comp_bp,
                "output_plan": final.get("output_plan"),
                "source_question": state.question,
            }
        elif "metric" in plan_meta:
            kind = "metric_plan"
            blueprint = {
                "plan": plan_meta,
                "output_plan": final.get("output_plan"),
                "source_question": state.question,
            }
        else:
            raise ValueError("skill_extract: 仅支持结构化指标计划、两期对比或异动归因会话固化为确定性 Skill")

    return store.save_skill(
        skill_id=uid("skill"),
        name=name,
        description=description or state.question[:120],
        kind=kind,
        blueprint=blueprint,
        owner=owner,
    )


def execute_skill(
    skill: dict,
    params: SkillRunParams,
    tools: Tools,
    store: Store,
    *,
    session_id: str | None = None,
) -> dict:
    """Replay a saved Skill deterministically (0 LLM calls) under the caller's live RLS & Column RBAC."""
    sid = session_id or uid("skill_run")
    state = State(session_id=sid, question=f"skill:{skill['name']}")
    kind = skill["kind"]
    bp = skill["blueprint"]

    if kind == "metric_plan":
        plan = Plan.model_validate(bp["plan"])
        updates: dict = {}
        if params.start:
            updates["start"] = params.start
        if params.end:
            updates["end"] = params.end
        if params.filters:
            updates["filters"] = {**plan.filters, **params.filters}
        plan = plan.model_copy(update=updates)
        if bp.get("output_plan"):
            state.output_plan = OutputPlan.model_validate(bp["output_plan"])
            state.output_origin = "skill_blueprint"
        obs = tools.call(state, "execute_sql", {"plan": plan.model_dump()})
        tools.call(state, "finalize_analysis", {"artifact": obs["artifact"]})
        store.save(state)
        return {
            "skill_id": skill["id"],
            "skill_name": skill["name"],
            "kind": kind,
            "llm_calls": 0,
            "cache_hits": state.cache_hits,
            "session_id": sid,
            "result": state.final,
        }

    if kind == "comparison_plan":
        comp = ComparisonPlan.model_validate(bp["comparison"])
        updates = {}
        if params.before or params.after:
            updates["time_preset"] = None
        if params.before:
            updates["before"] = params.before
        if params.after:
            updates["after"] = params.after
        if params.filters:
            updates["filters"] = {**comp.filters, **params.filters}
        comp = comp.model_copy(update=updates)
        comp = ComparisonPlan.model_validate(comp.model_dump())
        if bp.get("output_plan"):
            state.output_plan = OutputPlan.model_validate(bp["output_plan"])
            state.output_origin = "skill_blueprint"
        obs = tools.call(state, "execute_comparison", {"comparison": comp.model_dump(mode="json")})
        tools.call(state, "finalize_analysis", {"artifact": obs["artifact"]})
        store.save(state)
        return {
            "skill_id": skill["id"],
            "skill_name": skill["name"],
            "kind": kind,
            "llm_calls": 0,
            "cache_hits": state.cache_hits,
            "session_id": sid,
            "result": state.final,
        }

    if kind == "investigation_sop":
        goal = AnalysisGoal.model_validate(bp["goal"])
        updates = {}
        if params.before:
            updates["before"] = params.before
        if params.after:
            updates["after"] = params.after
        if params.filters:
            updates["filters"] = {**goal.filters, **params.filters}
        goal = goal.model_copy(update=updates)
        inv_tools = InvestigationTools(tools, goal)
        assessment = inv_tools.assess()
        if assessment["status"] != "ready":
            raise ValueError("skill_replay: " + "；".join(assessment.get("issues", ["目标不可执行"])))
        from chatbi.contracts import Investigation
        inv = Investigation(goal=goal, binding=inv_tools.binding(), assessment=assessment)
        state.workflow_data["investigation"] = inv.model_dump(mode="json")
        inv_tools.overview(state, inv)

        # Replay top-level dimensions saved in the SOP, then auto-drill top driver on depth-2 dimensions
        top_artifacts: dict[str, tuple[str, str | None]] = {}
        for step in bp.get("drilldown_steps", []):
            dim = step["dimension"]
            if step.get("depth", 1) == 1:
                inv = inv_tools.load(state)
                res = inv_tools.analyze_dimension(state, inv, AnalyzeDimension(dimension=dim))
                driver = (res["statistics"].get("top_positive_driver") or res["statistics"].get("top_negative_driver") or {}).get("key")
                top_artifacts[dim] = (res["artifact"], driver)
        for step in bp.get("drilldown_steps", []):
            if step.get("depth", 1) >= 2 and top_artifacts:
                parent_dim, (parent_aid, focus_key) = next(iter(top_artifacts.items()))
                if focus_key and step["dimension"] != parent_dim:
                    inv = inv_tools.load(state)
                    inv_tools.analyze_dimension(
                        state,
                        inv,
                        AnalyzeDimension(dimension=step["dimension"], parent_artifact=parent_aid, focus_key=str(focus_key)),
                    )
        inv = inv_tools.load(state)
        inv.stop_reason = "skill_sop_completed"
        inv_tools.build_report(state, inv, summary=f"按固化技能《{skill['name']}》零模型确定性重放完成。", complete=True)
        state.status = Status.COMPLETED
        store.save(state)
        return {
            "skill_id": skill["id"],
            "skill_name": skill["name"],
            "kind": kind,
            "llm_calls": 0,
            "cache_hits": state.cache_hits,
            "session_id": sid,
            "result": state.final,
        }

    raise ValueError(f"Unsupported skill kind: {kind}")
