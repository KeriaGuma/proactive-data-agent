"""5-Node Deterministic Workflow Runtime (detect -> ask -> generate -> check -> finalize) + LangGraph parity."""
from __future__ import annotations

import json
import time

from pydantic import Field

from chatbi.contracts import State, Status, Strict
from chatbi.engine.storage import dumps
from chatbi.orchestration.runtime import Limits, Runtime
from chatbi.orchestration.tools import Ask, ComparisonQuery, CrossSourceQuery, Query


class Detection(Strict):
    points: list[Ask] = Field(default_factory=list, max_length=4)


class WorkflowRuntime(Runtime):
    """Explicit 5-node state machine sharing tools, Hybrid RAG, and guardrails with handwritten/LangGraph runners."""

    def __init__(
        self,
        model,
        tools,
        store,
        *,
        limits: Limits | None = None,
        executor: str = "python",
        context_mode: str = "hybrid",
        on_event=None,
        cancel_event=None,
        trace_id: str | None = None,
    ):
        super().__init__(
            model,
            tools,
            store,
            limits=limits,
            runner="langgraph" if executor == "langgraph" else "workflow",
            context_mode=context_mode,
            ambiguity_gate=False,
            on_event=on_event,
            cancel_event=cancel_event,
            trace_id=trace_id,
        )

    def node(self, state: State) -> str:
        if not state.workflow_data.get("baseline_started"):
            state.workflow_data["baseline_started"] = True
            state.workflow_node = "detect"
        return state.workflow_node

    def step(self, state: State, begin: float, previous_elapsed: float) -> None:
        state.elapsed = previous_elapsed + time.monotonic() - begin
        node = self.node(state)
        if (
            state.tokens > self.limits.tokens
            or state.elapsed >= self.limits.seconds
            or (node in {"detect", "generate"} and state.steps >= self.limits.steps)
        ):
            state.status = Status.EXHAUSTED
            return
        self.store.event(state, {"type": "workflow_node", "node": node})
        if not state.workflow_data.get("context_loaded") and self.context_mode != "none":
            self.prime_context(state)

        if node == "detect":
            ask_schema = next(s["function"]["parameters"] for s in self.tools.schemas() if s["function"]["name"] == "ask_user")
            schema = {
                "type": "function",
                "function": {
                    "name": "detect_ambiguities",
                    "description": "检测待澄清的关键业务歧义，无歧义返回空列表。",
                    "parameters": {
                        "type": "object",
                        "properties": {"points": {"type": "array", "maxItems": 4, "items": ask_schema}},
                        "required": ["points"],
                        "additionalProperties": False,
                    },
                },
            }
            reply = self.model_reply(
                state,
                [schema],
                begin,
                previous_elapsed,
                "当前是歧义检测节点。只列出上下文与前序澄清无法确定、且会改变结果的歧义（R3有效订单、R6买家州已有默认，不问）。无歧义时 points=[]。",
                cap=1024,
            )
            if reply is None:
                return
            call = self._one_call(state, reply, "detect_ambiguities")
            if call is None:
                return
            try:
                detected = Detection.model_validate_json(call["function"]["arguments"])
                state.workflow_data["points"] = [p.model_dump() for p in detected.points]
                state.workflow_node = "ask" if detected.points else "generate"
                obs = {"accepted_points": len(detected.points)}
            except ValueError as e:
                obs = {"error": str(e)[:1000]}
            self._tool_msg(state, call, obs)
        elif node == "ask":
            points = state.workflow_data.get("points", [])
            if not points:
                state.workflow_node = "generate"
            else:
                args = points.pop(0)
                try:
                    obs = self.tools.call(state, "ask_user", args)
                    state.messages.append({"role": "assistant", "content": args["question"]})
                except ValueError as e:
                    obs = {"error": str(e)}
                    state.workflow_node = "detect"
                    state.messages.append({"role": "user", "content": "澄清参数不合法，请重新检测：" + str(e)})
                self.store.event(state, {"type": "action", "name": "ask_user", "arguments": dumps(args), "observation": obs, "automatic": True, "steps": state.steps})
        elif node == "generate":
            instruction = (
                "当前是查询生成/修复节点。严格按照用户要求的列、时间、排序和 Top N 生成查询，不附加多余列。"
                "前序澄清：" + dumps(state.clarifications)
            )
            names = ["execute_sql"]
            if self.tools.is_planned and self.tools.semantic_mode != "text":
                names.append("execute_comparison")
                if self.tools.cross_requested(state):
                    names.append("execute_cross_source")
            reply = self.model_reply(state, self.tools.schemas(names, state=state), begin, previous_elapsed, instruction)
            if reply is None:
                return
            call = self._one_call(state, reply, names)
            if call is None:
                return
            try:
                args = json.loads(call["function"]["arguments"])
                {"execute_comparison": ComparisonQuery, "execute_cross_source": CrossSourceQuery, "execute_sql": Query}[
                    call["function"]["name"]
                ].model_validate(args)
                state.workflow_data["query_call"] = call
                state.workflow_data["query_args"] = args
                state.workflow_node = "check"
            except ValueError as e:
                self._tool_msg(state, call, {"error": str(e)[:1000]})
        elif node == "check":
            call = state.workflow_data["query_call"]
            args = state.workflow_data["query_args"]
            orig_timeout = self.tools.db.timeout
            try:
                self.tools.db.timeout = min(orig_timeout, max(0.05, self.limits.seconds - state.elapsed))
                obs = self.tools.call(state, call["function"]["name"], args)
            except Exception as e:
                obs = {"error": f"{type(e).__name__}: {str(e)[:1000]}"}
            finally:
                self.tools.db.timeout = orig_timeout
            self._tool_msg(state, call, obs)
            self.store.event(state, {"type": "action", "name": call["function"]["name"], "arguments": dumps(args), "observation": obs, "steps": state.steps})
            if "error" in obs:
                repairs = state.workflow_data.get("repairs", 0) + 1
                state.workflow_data["repairs"] = repairs
                if repairs > 2:
                    state.status, state.error = Status.FAILED, "max_repairs: 查询在两次修复后仍失败"
                else:
                    state.workflow_node = "generate"
            else:
                state.workflow_data["result"] = obs["artifact"]
                state.workflow_node = "finalize"
        elif node == "finalize":
            args = {"artifact": state.workflow_data["result"]}
            try:
                obs = self.tools.call(state, "finalize_analysis", args)
            except ValueError as e:
                obs = {"error": str(e)[:1000]}
                state.messages.append({"role": "user", "content": "交付契约检查未通过，请修复查询：" + str(e)[:1000]})
                repairs = state.workflow_data.get("repairs", 0) + 1
                state.workflow_data["repairs"] = repairs
                if repairs > 2:
                    state.status, state.error = Status.FAILED, "max_repairs: 两次修复后仍不满足交付契约"
                else:
                    state.workflow_node = "generate"
            self.store.event(state, {"type": "action", "name": "finalize_analysis", "arguments": dumps(args), "observation": obs, "automatic": True, "steps": state.steps})
        self.store.save(state)

    def _one_call(self, state: State, reply, name_or_names):
        names = [name_or_names] if isinstance(name_or_names, str) else list(name_or_names)
        desc = " / ".join(names)
        calls = reply.message.get("tool_calls", [])
        if len(calls) != 1:
            state.messages.append({"role": "user", "content": f"当前节点必须且只能调用一个工具: {desc}"})
            self.store.save(state)
            return None
        state.messages.append(reply.message)
        call = calls[0]
        if call["function"]["name"] not in names:
            self._tool_msg(state, call, {"error": f"当前节点仅允许调用: {desc}"})
            return None
        return call

    @staticmethod
    def _tool_msg(state: State, call: dict, observation: dict) -> None:
        state.messages.append({"role": "tool", "tool_call_id": call["id"], "content": dumps(observation)})

    def _graph(self, state: State, begin: float, previous_elapsed: float) -> None:
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(dict)

        def tick(_):
            self.step(state, begin, previous_elapsed)
            return {"status": state.status.value, "node": state.workflow_node}

        graph.add_conditional_edges(START, lambda _: self.node(state))
        for n in ("detect", "ask", "generate", "check", "finalize"):
            graph.add_node(n, tick)
            graph.add_conditional_edges(n, lambda _: self.node(state) if state.status == Status.RUNNING else END)
        graph.compile().invoke({}, {"recursion_limit": self.limits.steps * 4 + 20})
