"""Bidirectional Feishu (飞书) Digital Employee Bot: Card Action Callbacks, Thread ChatOps & WebSocket Runner."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Callable

from pydantic import Field

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import Plan, Status, Strict, uid
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.notifications.feishu import build_feishu_card
from chatbi.ontology.model import AlertActionRequest, AlertRecord
from chatbi.orchestration.router import AdaptiveOrchestrator
from chatbi.orchestration.tools import Tools

if TYPE_CHECKING:
    from chatbi.api.auth import PrincipalRegistry
    from chatbi.models import Model
    from chatbi.proactive.sentinel import ProactiveSentinel

_MENTION_CLEAN = re.compile(r"@_user_\d+|@DataAgent|@ChatBI", re.I)

_DETERMINISTIC_METRIC_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("准时率", "on_time", "送达", "履约"), "on_time_rate"),
    (("评分", "评价", "星级", "avg_review", "review"), "avg_review"),
    (("客单价", "笔单价", "aov"), "aov"),
    (("买家", "客户数", "用户数", "buyers"), "buyers"),
    (("订单量", "单量", "订单数", "orders"), "orders"),
    (("实付", "支付金额", "paid_amount"), "paid_amount"),
    (("商品额", "商品金额", "不含运费", "item_sales"), "item_sales"),
    (("gmv", "成交额", "交易额", "总额"), "gmv"),
]


class FeishuThreadAskRequest(Strict):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, max_length=120)
    alert_id: str | None = Field(default=None, max_length=120)
    report_id: str | None = Field(default=None, max_length=120)


class RateLimitExceeded(PermissionError):
    pass


def _parse_chat_principals(raw: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in (raw or "").split(","):
        if ":" in item:
            cid, prin = item.split(":", 1)
            if cid.strip() and prin.strip():
                mapping[cid.strip()] = prin.strip()
    return mapping


class FeishuBotService:
    """Handles Feishu webhook events, interactive card callbacks, and thread-contextual follow-up queries."""

    def __init__(
        self,
        *,
        database_path: str,
        store: Store,
        sentinel: ProactiveSentinel,
        catalog: Catalog | None = None,
        principals: PrincipalRegistry | None = None,
        retriever: HybridRetriever | None = None,
        model_factory: Callable[[], Model] | None = None,
        verification_token: str | None = None,
        chat_principals: dict[str, str] | None = None,
        rate_limit_per_min: int = 10,
        workbench_base_url: str = "http://127.0.0.1:8010",
    ):
        self.database_path = database_path
        self.store = store
        self.sentinel = sentinel
        self.catalog = catalog or sentinel.catalog
        self.principals = principals or sentinel.principals
        self.retriever = retriever or HybridRetriever(self.catalog, knowledge_dir=ASSETS_ROOT / "knowledge", store=store)
        self.model_factory = model_factory
        self.verification_token = (
            verification_token if verification_token is not None else os.getenv("FEISHU_VERIFICATION_TOKEN", "")
        ).strip()
        self.chat_principals: dict[str, str] = (
            dict(chat_principals)
            if chat_principals is not None
            else _parse_chat_principals(os.getenv("FEISHU_CHAT_PRINCIPALS", ""))
        )
        self.rate_limit_per_min = max(1, int(rate_limit_per_min))
        self._rate_lock = threading.Lock()
        self._rate_buckets: dict[str, deque[float]] = {}
        self.workbench_base_url = workbench_base_url

    def _check_rate_limit(self, bucket_key: str) -> None:
        now = time.monotonic()
        with self._rate_lock:
            q = self._rate_buckets.setdefault(bucket_key, deque())
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= self.rate_limit_per_min:
                raise RateLimitExceeded(f"飞书追问触发频控上限（每分钟最多 {self.rate_limit_per_min} 次），请稍后再试")
            q.append(now)

    def _verify_token(self, payload: dict[str, Any], *, trusted_ws: bool = False) -> None:
        if trusted_ws:
            return
        if not self.verification_token:
            raise PermissionError(
                "Fail-Closed: 未配置 FEISHU_VERIFICATION_TOKEN，已拒绝外部 HTTP Webhook 请求（本地推荐使用 WebSocket 长连接模式）"
            )
        tok = payload.get("token") or (payload.get("header") or {}).get("token") or ""
        if tok != self.verification_token:
            raise PermissionError("Feishu verification token mismatch")

    def _resolve_chat_principal(self, chat_id: str | None) -> str:
        if chat_id and chat_id in self.chat_principals:
            return self.chat_principals[chat_id]
        raise PermissionError(
            f"未授权的飞书群组/会话（chat_id={chat_id or 'unknown'}）：请在 FEISHU_CHAT_PRINCIPALS 中显式绑定最小权限租户，禁止默认提权"
        )

    def handle_card_action(
        self,
        payload: dict[str, Any],
        *,
        actor_override: str | None = None,
        trusted_ws: bool = False,
    ) -> dict[str, Any]:
        """Process a Feishu Interactive Card button click and return in-place updated card + toast."""
        if actor_override is None:
            self._verify_token(payload, trusted_ws=trusted_ws)
        action_block = payload.get("action") or {}
        val = action_block.get("value") or payload.get("value") or {}
        if isinstance(val, str):
            val = json.loads(val)

        alert_id = str(val.get("alert_id") or "")
        act_name = str(val.get("action") or "")
        if not alert_id or act_name not in {"acknowledge", "resolve", "false_positive", "deep_research"}:
            raise ValueError(f"Unsupported Feishu card action payload: {val}")

        raw_alert = self.store.get_alert(alert_id)
        if not raw_alert:
            raise KeyError(f"Alert not found: {alert_id}")

        if actor_override is not None:
            actor = actor_override
        else:
            chat_id = str((payload.get("context") or {}).get("open_chat_id") or payload.get("open_chat_id") or "")
            actor = self._resolve_chat_principal(chat_id) if self.chat_principals else raw_alert["principal"]
            if actor != "hq_analyst" and actor != raw_alert["principal"]:
                raise PermissionError("当前飞书群组无权操作其他租户范围的告警卡片")

        self._check_rate_limit(f"card:{actor}")
        req = AlertActionRequest(
            action=act_name,
            note=str(val.get("note") or "飞书交互卡片一键回调操作"),
            register_event_name=val.get("register_event_name") or ("飞书群人工确认已知活动" if act_name == "false_positive" else None),
            suppress_future=True,
        )
        res = self.sentinel.apply_action(alert_id, req, actor_principal=actor)
        updated_record = AlertRecord.model_validate(res["alert"])
        principal_obj = self.principals.resolve(updated_record.principal)
        target_ch = self.sentinel.ontology.resolve_channel(principal_obj.scope.allowed_values)
        refreshed_card = build_feishu_card(
            updated_record,
            workbench_base_url=self.workbench_base_url,
            target_channel=target_ch,
        )
        toast_msg = {
            "acknowledge": "已确认跟进该告警",
            "resolve": "已将该告警标记为结案",
            "false_positive": "已标为已知事件并回流业务本体日历",
            "deep_research": "已完成跨指标与非结构化评论融合深度研究",
        }[act_name]
        return {
            "toast": {"type": "success", "content": toast_msg},
            "card": refreshed_card["card"],
            "alert": res["alert"],
            "ontology_event_created": res.get("ontology_event_created"),
            "deep_research": res.get("deep_research"),
        }

    def handle_event_webhook(self, payload: dict[str, Any], *, trusted_ws: bool = False) -> dict[str, Any]:
        """Handle Feishu Event Subscription v2 (`url_verification` handshake + `im.message.receive_v1`)."""
        self._verify_token(payload, trusted_ws=trusted_ws)
        if payload.get("type") == "url_verification" or "challenge" in payload:
            return {"challenge": payload["challenge"]}

        header = payload.get("header") or {}
        event_id = str(header.get("event_id") or "")
        if event_id and not self.store.mark_feishu_event_seen(event_id):
            return {"ok": True, "dedup_skipped": True}

        event_type = header.get("event_type") or payload.get("type")
        if event_type == "im.message.receive_v1":
            ev = payload.get("event") or {}
            msg = ev.get("message") or {}
            chat_id = str(msg.get("chat_id") or "")
            message_id = str(msg.get("message_id") or "")
            root_id = str(msg.get("root_id") or "")
            thread_id = str(msg.get("thread_id") or root_id or chat_id or uid("fs_thr"))
            raw_content = msg.get("content") or "{}"
            try:
                text = json.loads(raw_content).get("text", "") if isinstance(raw_content, str) else str(raw_content)
            except Exception:
                text = str(raw_content)
            clean_q = _MENTION_CLEAN.sub("", text).strip()
            if not clean_q:
                return {"ok": True, "ignored": "empty_question"}

            # Least-privilege principal resolution: explicit chat_id mapping -> bound thread/alert -> fail-closed
            bound = self.store.get_feishu_thread(thread_id) or (self.store.get_feishu_thread(root_id) if root_id else None)
            mapped_principal: str | None = None
            if chat_id and chat_id in self.chat_principals:
                mapped_principal = self.chat_principals[chat_id]
            elif bound:
                mapped_principal = bound["principal"]
            elif payload.get("alert_id"):
                raw_a = self.store.get_alert(str(payload["alert_id"]))
                if raw_a and not self.chat_principals:
                    mapped_principal = raw_a["principal"]
            if not mapped_principal:
                mapped_principal = self._resolve_chat_principal(chat_id)

            reply = self.answer_thread_question(
                FeishuThreadAskRequest(
                    question=clean_q,
                    thread_id=thread_id,
                    alert_id=payload.get("alert_id") or (bound["alert_id"] if bound else None),
                ),
                caller_principal=mapped_principal,
            )
            return {"ok": True, "message_id": message_id, "chat_id": chat_id, "reply": reply}

        return {"ok": True, "ignored": str(event_type)}

    def answer_thread_question(
        self,
        req: FeishuThreadAskRequest,
        *,
        caller_principal: str | None = None,
    ) -> dict[str, Any]:
        """Answer a follow-up question in a Feishu alert/report thread, inheriting RLS scope & period context."""
        clean_q = _MENTION_CLEAN.sub("", req.question).strip()
        thread_id = req.thread_id or (f"thr_{req.alert_id}" if req.alert_id else (f"thr_{req.report_id}" if req.report_id else uid("thr")))

        bound = self.store.get_feishu_thread(thread_id)
        ctx: dict[str, Any] = dict(bound["context"]) if bound else {}
        alert_id = req.alert_id or (bound["alert_id"] if bound else None)
        report_id = req.report_id or (bound["report_id"] if bound else None)

        if alert_id and not ctx:
            raw_alert = self.store.get_alert(alert_id)
            if not raw_alert:
                raise KeyError(f"Alert not found: {alert_id}")
            if caller_principal and caller_principal != "hq_analyst" and raw_alert["principal"] != caller_principal:
                raise PermissionError("无权在非本人授权范围的告警线程中追问")
            ctx = {
                "origin": "alert",
                "alert_id": alert_id,
                "metric": raw_alert["metric"],
                "before": raw_alert["before"],
                "after": raw_alert["after"],
                "title": raw_alert["title"],
                "summary": raw_alert["summary"],
                "principal": raw_alert["principal"],
            }
        elif report_id and not ctx:
            raw_rep = self.store.get_briefing(report_id)
            if not raw_rep:
                raise KeyError(f"Briefing report not found: {report_id}")
            if caller_principal and caller_principal != "hq_analyst" and raw_rep["principal"] != caller_principal:
                raise PermissionError("无权在非本人授权范围的经营报告线程中追问")
            ctx = {
                "origin": "briefing",
                "report_id": report_id,
                "metric": "gmv",
                "before": raw_rep["before"],
                "after": raw_rep["after"],
                "title": raw_rep["title"],
                "summary": raw_rep["executive_summary"],
                "principal": raw_rep["principal"],
            }

        eff_principal_id = caller_principal or (bound["principal"] if bound else ctx.get("principal"))
        if not eff_principal_id:
            raise PermissionError("未识别调用者租户身份，拒绝执行默认提权查询")
        self._check_rate_limit(f"ask:{eff_principal_id}:{thread_id}")
        principal = self.principals.resolve(eff_principal_id)
        session_id = bound["session_id"] if bound else f"{principal.username}::feishu_{thread_id}"

        self.store.bind_feishu_thread(
            thread_id=thread_id,
            principal=principal.username,
            session_id=session_id,
            context=ctx,
            alert_id=alert_id,
            report_id=report_id,
        )

        db = Database(
            self.database_path,
            tenant_scope=principal.scope,
            rls_policies=self.catalog.rls_policies,
            restricted_columns=self.catalog.restricted_columns,
        )

        # Construct contextualized prompt on first turn of thread
        augmented_msg = clean_q
        if ctx and self.store.load(session_id) is None:
            b_p, a_p = ctx.get("before") or {}, ctx.get("after") or {}
            augmented_msg = (
                f"【当前飞书告警/报告线程背景：标题={ctx.get('title', '')}；"
                f"基期={b_p.get('start', '')}~{b_p.get('end', '')}；本期={a_p.get('start', '')}~{a_p.get('end', '')}】\n"
                f"用户追问：{clean_q}"
            )

        model = None
        if self.model_factory is not None:
            try:
                model = self.model_factory()
            except Exception:
                model = None

        answer_mode = "llm_orchestrator"
        columns: list[str] = []
        rows: list[list[Any]] = []
        sql_used = ""
        answer_text = ""

        if model is not None:
            tools = Tools(db, self.catalog, self.store, knowledge_dir=ASSETS_ROOT / "knowledge", retriever=self.retriever, policy="cached_planned")
            orch = AdaptiveOrchestrator(model, tools, self.store)
            st = orch.handle(session_id, augmented_msg, mode="auto")
            if st.status == Status.WAITING and st.pending:
                answer_text = f"需要确认口径 [{st.pending.get('term', '')}]：{st.pending.get('question', '')}"
            elif st.status == Status.COMPLETED and st.final:
                if st.final.get("kind") == "investigation_report":
                    rep = st.final["report"]
                    answer_text = rep.get("summary") or f"已完成异动归因（查库 {rep.get('database_executions', 0)} 次）。"
                else:
                    columns = st.final.get("columns") or []
                    rows = (st.final.get("preview") or [])[:8]
                    sql_used = st.final.get("sql") or ""
                    answer_text = f"已完成查询，共返回 {st.final.get('row_count', len(rows))} 行结果（租户权限 `{principal.username}`）。"
            else:
                model = None  # Fall back cleanly to deterministic metric compiler if LLM errored

        if model is None:
            answer_mode = "deterministic_compiler_fallback"
            columns, rows, sql_used, answer_text = self._deterministic_thread_answer(db, clean_q, ctx, principal.username)

        reply_card = self._build_thread_reply_card(
            question=clean_q,
            answer_text=answer_text,
            columns=columns,
            rows=rows,
            principal=principal.username,
            rls_scope=principal.scope.allowed_values or ["ALL"],
            thread_id=thread_id,
            mode=answer_mode,
        )
        return {
            "thread_id": thread_id,
            "session_id": session_id,
            "principal": principal.username,
            "rls_scope": principal.scope.allowed_values or ["ALL"],
            "mode": answer_mode,
            "question": clean_q,
            "answer_text": answer_text,
            "columns": columns,
            "rows": rows,
            "sql": sql_used,
            "feishu_reply_card": reply_card,
        }

    def _deterministic_thread_answer(
        self,
        db: Database,
        question: str,
        ctx: dict[str, Any],
        principal_name: str,
    ) -> tuple[list[str], list[list[Any]], str, str]:
        q_low = question.lower()
        metric = ctx.get("metric") or "gmv"
        for kw_tuple, m_id in _DETERMINISTIC_METRIC_HINTS:
            if any(kw in q_low for kw in kw_tuple) and m_id in self.catalog.contracts:
                metric = m_id
                break

        dims: list[str] = []
        supported = set(self.catalog.contracts.get(metric, {}).get("dimensions", []))
        if any(w in q_low for w in ("各州", "按州", "分州", "地区", "state")) and "buyer_state" in supported:
            dims = ["buyer_state"]
        elif any(w in q_low for w in ("类目", "品类", "category")) and "category" in supported:
            dims = ["category"]
        elif any(w in q_low for w in ("按月", "月份", "趋势", "month")) and "month" in supported:
            dims = ["month"]

        after_p = ctx.get("after") or {}
        start = after_p.get("start") or str(self.catalog.spec.start)
        end = after_p.get("end") or str(self.catalog.spec.end)
        plan = Plan(metric=metric, dimensions=dims, start=start, end=end)
        sql, _ = self.catalog.compile(plan)
        tbl = db.execute(sql)
        rows = [[str(c) if hasattr(c, "quantize") else c for c in r] for r in tbl.rows[:8]]
        m_label = self.catalog.metrics.get(metric, {}).get("name", metric)
        txt = f"基于当前线程上下文（周期 `{start} ~ {end}`，租户 `{principal_name}`），为您核算出 **{m_label}** 结果如下："
        return tbl.columns, rows, sql, txt

    @staticmethod
    def _build_thread_reply_card(
        *,
        question: str,
        answer_text: str,
        columns: list[str],
        rows: list[list[Any]],
        principal: str,
        rls_scope: list[str],
        thread_id: str,
        mode: str,
    ) -> dict[str, Any]:
        md_table = ""
        if columns and rows:
            hdr = " | ".join(columns)
            sep = " | ".join("---" for _ in columns)
            body = "\n".join(" | ".join(str(v) for v in r) for r in rows[:6])
            md_table = f"\n\n| {hdr} |\n| {sep} |\n" + "\n".join(f"| {' | '.join(str(v) for v in r)} |" for r in rows[:6])

        return {
            "msg_type": "interactive",
            "card": {
                "config": {"wide_screen_mode": True},
                "header": {
                    "template": "turquoise",
                    "title": {"tag": "plain_text", "content": "🤖 Data Agent 线程追问回复"},
                },
                "elements": [
                    {"tag": "markdown", "content": f"**追问**：{question}\n\n{answer_text}{md_table}"},
                    {"tag": "hr"},
                    {
                        "tag": "note",
                        "elements": [
                            {
                                "tag": "plain_text",
                                "content": f"Thread: {thread_id} | RLS: {principal} ({','.join(rls_scope)}) | Mode: {mode} | AST Guardrail: PASSED",
                            }
                        ],
                    },
                ],
            },
        }
