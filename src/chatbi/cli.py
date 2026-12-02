"""Unified CLI for data import, deterministic queries, interactive ask/investigate, eval worker, and server."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from chatbi.context.embeddings import HTTPEmbedder
from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import AnalysisGoal, Period, Plan, TenantScope, uid
from chatbi.engine.database import Database, import_olist
from chatbi.engine.storage import Store, dumps
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog
from chatbi.models import HTTPModel
from chatbi.ontology.bootstrapper import AutoSemanticBootstrapper
from chatbi.orchestration.investigation import InvestigationRuntime
from chatbi.orchestration.runtime import Runtime
from chatbi.orchestration.tools import Tools
from chatbi.orchestration.workflow import WorkflowRuntime


def _build_tools(
    database: str,
    state_db: str,
    *,
    semantic_mode: str = "checked",
    enforce_output: bool = True,
    policy: str = "cached_planned",
    context_mode: str = "hybrid",
    scope_values: list[str] | None = None,
) -> tuple[Tools, Store, Catalog]:
    cat = Catalog()
    store = Store(state_db)
    scope = (
        TenantScope(principal="cli_scoped", department="scoped", dimension="buyer_state", allowed_values=scope_values)
        if scope_values
        else TenantScope()
    )
    db = Database(database, tenant_scope=scope, rls_policies=cat.rls_policies)
    retriever = None
    if context_mode == "hybrid":
        retriever = HybridRetriever(
            cat,
            knowledge_dir=ASSETS_ROOT / "knowledge",
            embedder=HTTPEmbedder.from_env(),
            store=store,
        )
    tools = Tools(
        db,
        cat,
        store,
        knowledge_dir=ASSETS_ROOT / "knowledge",
        retriever=retriever,
        semantic_mode=semantic_mode,
        enforce_output=enforce_output,
        policy=policy,
    )
    return tools, store, cat


def main(argv: list[str] | None = None) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(prog="chatbi", description="ChatBI Agent CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_imp = sub.add_parser("import-olist", help="Import raw Olist CSVs into a fresh read-only DuckDB file")
    p_imp.add_argument("--raw-dir", type=Path, required=True)
    p_imp.add_argument("--output", type=Path, default=Path("var/olist.duckdb"))

    p_qry = sub.add_parser("query", help="Compile and execute a deterministic JSON metric Plan without LLM")
    p_qry.add_argument("--database", default="var/olist.duckdb")
    p_qry.add_argument("--plan", required=True, help="JSON serialized Plan")
    p_qry.add_argument("--scope", nargs="*", help="Optional allowed buyer_state codes for AST RLS test")

    p_ask = sub.add_parser("ask", help="Interactive NL2SQL / ChatBI turn via local CLI credentials")
    p_ask.add_argument("--database", default="var/olist.duckdb")
    p_ask.add_argument("--state-db", default="var/state.sqlite")
    p_ask.add_argument("--session", default=uid("session"))
    p_ask.add_argument("--message", required=True)
    p_ask.add_argument("--clarification-id")
    p_ask.add_argument("--runner", choices=["agent", "workflow", "langgraph"], default="agent")
    p_ask.add_argument("--context-mode", choices=["hybrid", "full"], default="hybrid")

    p_inv = sub.add_parser("investigate", help="Run autonomous root-cause investigation")
    p_inv.add_argument("--database", default="var/olist.duckdb")
    p_inv.add_argument("--state-db", default="var/state.sqlite")
    p_inv.add_argument("--session", default=uid("inv"))
    p_inv.add_argument("--metric", default="item_sales")
    p_inv.add_argument("--before", nargs=2, metavar=("START", "END"), required=True)
    p_inv.add_argument("--after", nargs=2, metavar=("START", "END"), required=True)
    p_inv.add_argument("--message", default="请分析两期指标变化的结构性原因。")
    p_inv.add_argument("--scope", nargs="*")

    p_wrk = sub.add_parser("worker", help="Subprocess isolated worker for evaluation harness (reads JSON request from stdin)")
    p_wrk.add_argument("--database", required=True)
    p_wrk.add_argument("--state-db", required=True)
    p_wrk.add_argument("--runner", choices=["agent", "workflow", "langgraph"], default="agent")
    p_wrk.add_argument("--semantic-mode", choices=["text", "checked"], default="checked")
    p_wrk.add_argument("--context-mode", choices=["hybrid", "full", "none"], default="hybrid")
    p_wrk.add_argument("--execution-policy", choices=["legacy", "efficient", "planned", "cached_planned"], default="planned")
    p_wrk.add_argument("--no-output-contracts", action="store_true")
    p_wrk.add_argument("--no-ambiguity-gate", action="store_true")

    p_srv = sub.add_parser("serve", help="Start FastAPI SSE Workbench server")
    p_srv.add_argument("--database", default="var/olist.duckdb")
    p_srv.add_argument("--state-db", default="var/state.sqlite")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8010)
    p_srv.add_argument("--watchdog", action="store_true", help="Enable background Proactive Watchdog daemon")
    p_srv.add_argument("--watchdog-interval", type=int, default=300, help="Watchdog scan interval in seconds")

    p_wd = sub.add_parser("watchdog", help="Run Proactive Data Agent Watchdog (one-shot scan or resident daemon)")
    p_wd.add_argument("--database", default="var/olist.duckdb")
    p_wd.add_argument("--state-db", default="var/state.sqlite")
    p_wd.add_argument("--daemon", action="store_true", help="Run continuously as a resident bot")
    p_wd.add_argument("--interval", type=int, default=300, help="Scan interval in seconds for daemon mode")
    p_wd.add_argument("--force", action="store_true", help="Ignore dedup cache and re-evaluate all monitors")
    p_wd.add_argument("--feishu-webhook", default=None, help="Optional Feishu custom bot webhook URL")
    p_wd.add_argument("--feishu-secret", default=None, help="Optional Feishu webhook HMAC secret")

    p_br = sub.add_parser("briefing", help="Generate an Executive Business Insights Report (supports executive vs full_trace scope)")
    p_br.add_argument("--database", default="var/olist.duckdb")
    p_br.add_argument("--state-db", default="var/state.sqlite")
    p_br.add_argument("--principal", default="hq_analyst")
    p_br.add_argument("--window-policy", choices=["rolling_mom", "rolling_7d_wow", "mtd_vs_prev"], default="rolling_mom")
    p_br.add_argument("--scope", choices=["executive", "full_trace"], default="executive")

    p_fb = sub.add_parser("feishu-bot", help="Start Feishu bidirectional Digital Employee WebSocket long-connection bot")
    p_fb.add_argument("--database", default="var/olist.duckdb")
    p_fb.add_argument("--state-db", default="var/state.sqlite")
    p_fb.add_argument("--push-chat-id", default=None, help="Optional Feishu chat_id to push latest open alerts on startup and bind thread IDs")

    p_bs = sub.add_parser(
        "bootstrap-semantics",
        help="Run zero-leakage Verifiable RSI semantic bootstrapping on any SQLite database -> auto_semantics.yaml",
    )
    p_bs.add_argument("--sqlite-db", type=Path, required=True, help="Path to target read-only SQLite database")
    p_bs.add_argument("--output", type=Path, default=None, help="Output YAML path (defaults to var/<db>_auto_semantics.yaml)")
    p_bs.add_argument("--with-llm", action="store_true", help="Enable flagship LLM hypothesis generation + SQLite falsification")
    p_bs.add_argument("--model", default=None, help="Optional model override when --with-llm is set (defaults to CHATBI_STRONG_MODEL/CHATBI_MODEL)")
    p_bs.add_argument("--sample-limit", type=int, default=5000, help="Row sample cap per probe (default 5000)")

    args = parser.parse_args(argv)

    if args.cmd == "import-olist":
        manifest = import_olist(args.raw_dir, args.output)
        print(dumps(manifest))
        return

    if args.cmd == "query":
        cat = Catalog()
        scope = (
            TenantScope(principal="cli", department="scoped", dimension="buyer_state", allowed_values=args.scope)
            if args.scope
            else TenantScope()
        )
        db = Database(args.database, tenant_scope=scope, rls_policies=cat.rls_policies)
        plan = Plan.model_validate_json(args.plan)
        sql, checks = cat.compile(plan)
        tbl = db.execute(sql)
        print(dumps({"sql": sql, "checks": [c.model_dump() for c in checks], "table": tbl}))
        return

    if args.cmd == "ask":
        tools, store, _ = _build_tools(args.database, args.state_db, context_mode=args.context_mode)
        model = HTTPModel.from_env()
        rt = (
            Runtime(model, tools, store, context_mode=args.context_mode)
            if args.runner == "agent"
            else WorkflowRuntime(model, tools, store, executor="langgraph" if args.runner == "langgraph" else "python", context_mode=args.context_mode)
        )
        state = rt.turn(args.session, args.message, clarification_id=args.clarification_id)
        print(dumps(state.model_dump(exclude={"messages"})))
        return

    if args.cmd == "investigate":
        tools, store, _ = _build_tools(args.database, args.state_db, scope_values=args.scope)
        model = HTTPModel.from_env()
        goal = AnalysisGoal(
            metric=args.metric,
            before=Period(start=args.before[0], end=args.before[1]),
            after=Period(start=args.after[0], end=args.after[1]),
            mode="investigate",
        )
        rt = InvestigationRuntime(model, tools, store, goal)
        state = rt.turn(args.session, args.message)
        print(dumps(state.model_dump(exclude={"messages"})))
        return

    if args.cmd == "worker":
        req = json.loads(sys.stdin.read())
        tools, store, _ = _build_tools(
            args.database,
            args.state_db,
            semantic_mode=args.semantic_mode,
            enforce_output=not args.no_output_contracts,
            policy=args.execution_policy,
            context_mode=args.context_mode,
        )
        model = HTTPModel.from_env()
        if args.runner == "agent":
            rt = Runtime(
                model,
                tools,
                store,
                context_mode=args.context_mode,
                ambiguity_gate=not args.no_ambiguity_gate,
            )
        else:
            rt = WorkflowRuntime(
                model,
                tools,
                store,
                executor="langgraph" if args.runner == "langgraph" else "python",
                context_mode=args.context_mode,
            )
        state = rt.turn(
            req["session_id"],
            req.get("message", ""),
            request_id=req.get("request_id"),
            clarification_id=req.get("clarification_id"),
        )
        print(dumps(state))
        return

    if args.cmd == "serve":
        from chatbi.api.app import create_app
        app = create_app(
            database_path=args.database,
            state_db_path=args.state_db,
            enable_watchdog_daemon=args.watchdog,
            watchdog_interval_seconds=args.watchdog_interval,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.cmd == "watchdog":
        import time as _time
        from chatbi.notifications.base import NotificationHub
        from chatbi.notifications.feishu import FeishuNotifier
        from chatbi.proactive.scheduler import ProactiveScheduler
        from chatbi.proactive.sentinel import ProactiveSentinel

        store = Store(args.state_db)
        hub = NotificationHub(
            [FeishuNotifier(webhook_url=args.feishu_webhook, webhook_secret=args.feishu_secret)]
        )
        sentinel = ProactiveSentinel(database_path=args.database, store=store, hub=hub)
        if not args.daemon:
            summary = sentinel.scan_all(trigger="cli_once", force=args.force)
            print(dumps(summary))
            return
        sched = ProactiveScheduler(sentinel, interval_seconds=args.interval)
        sched.start()
        print(f"ChatBI Proactive Watchdog daemon started (interval={args.interval}s). Press Ctrl+C to stop.")
        try:
            while True:
                _time.sleep(1)
        except KeyboardInterrupt:
            sched.stop()
            print("Watchdog stopped.")
        return

    if args.cmd == "briefing":
        from chatbi.proactive.briefing import BriefingGenerateRequest, ExecutiveBriefingEngine

        store = Store(args.state_db)
        engine = ExecutiveBriefingEngine(
            database_path=args.database,
            store=store,
            model_factory=(lambda: HTTPModel.from_env()) if os.getenv("CHATBI_API_KEY") else None,
        )
        rep = engine.generate(
            BriefingGenerateRequest(window_policy=args.window_policy, share_scope=args.scope),
            principal_id=args.principal,
        )
        print(dumps(rep))
        return

    if args.cmd == "feishu-bot":
        app_id = os.getenv("FEISHU_APP_ID", "").strip()
        app_secret = os.getenv("FEISHU_APP_SECRET", "").strip()
        if not app_id or not app_secret:
            print(
                "Feishu WebSocket Long-Connection requires FEISHU_APP_ID and FEISHU_APP_SECRET in .env.\n"
                "Tip: Without Feishu enterprise credentials, run `chatbi serve` to use the built-in Feishu Interactive Sandbox & HTTP callbacks.",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            import lark_oapi as lark  # type: ignore
            from lark_oapi.api.im.v1 import (  # type: ignore
                CreateMessageRequest,
                CreateMessageRequestBody,
                ReplyMessageRequest,
                ReplyMessageRequestBody,
            )
            from lark_oapi.event.callback.model.p2_card_action_trigger import (  # type: ignore
                P2CardActionTriggerResponse,
            )
        except ImportError:
            print("Install optional Feishu SDK first: `.venv/bin/pip install lark-oapi`", file=sys.stderr)
            sys.exit(1)
        from chatbi.notifications.feishu import build_feishu_card
        from chatbi.notifications.feishu_bot import FeishuBotService
        from chatbi.ontology.model import AlertRecord
        from chatbi.proactive.sentinel import ProactiveSentinel

        store = Store(args.state_db)
        m_fac = (lambda: HTTPModel.from_env()) if os.getenv("CHATBI_API_KEY") else None
        sentinel = ProactiveSentinel(database_path=args.database, store=store, model_factory=m_fac)
        bot = FeishuBotService(database_path=args.database, store=store, sentinel=sentinel, model_factory=m_fac)
        api_client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()

        if args.push_chat_id:
            sentinel.scan_all(trigger="feishu_bot_startup", force=False)
            chat_principal = bot.chat_principals.get(args.push_chat_id)
            if not chat_principal:
                print(
                    f"[WARNING] chat_id={args.push_chat_id} not in FEISHU_CHAT_PRINCIPALS; skipping startup push to avoid cross-tenant leak.",
                    file=sys.stderr,
                )
            else:
                for raw_a in store.list_alerts(principal=chat_principal, status="open", limit=3):
                    card_payload = build_feishu_card(AlertRecord.model_validate(raw_a))
                    req = (
                        CreateMessageRequest.builder()
                        .receive_id_type("chat_id")
                        .request_body(
                            CreateMessageRequestBody.builder()
                            .receive_id(args.push_chat_id)
                            .msg_type("interactive")
                            .content(json.dumps(card_payload["card"], ensure_ascii=False))
                            .build()
                        )
                        .build()
                    )
                    resp = api_client.im.v1.message.create(req)
                    if resp.success() and resp.data and resp.data.message_id:
                        store.bind_feishu_thread(
                            thread_id=resp.data.message_id,
                            principal=chat_principal,
                            session_id=f"{chat_principal}::feishu_{resp.data.message_id}",
                            context={
                                "origin": "alert",
                                "alert_id": raw_a["id"],
                                "metric": raw_a["metric"],
                                "before": raw_a["before"],
                                "after": raw_a["after"],
                                "title": raw_a["title"],
                                "summary": raw_a["summary"],
                                "principal": chat_principal,
                            },
                            alert_id=raw_a["id"],
                        )

        def _reply_card(message_id: str, card_obj: dict) -> None:
            req = (
                ReplyMessageRequest.builder()
                .message_id(message_id)
                .request_body(
                    ReplyMessageRequestBody.builder()
                    .msg_type("interactive")
                    .content(json.dumps(card_obj, ensure_ascii=False))
                    .build()
                )
                .build()
            )
            api_client.im.v1.message.reply(req)

        def _on_msg(data) -> None:
            raw = json.loads(lark.JSON.marshal(data))
            msg_id = str(((raw.get("event") or {}).get("message") or {}).get("message_id") or "")
            try:
                res = bot.handle_event_webhook(raw, trusted_ws=True)
                reply_card = ((res.get("reply") or {}).get("feishu_reply_card") or {}).get("card")
                if msg_id and reply_card:
                    _reply_card(msg_id, reply_card)
            except PermissionError as exc:
                if msg_id:
                    _reply_card(
                        msg_id,
                        {
                            "config": {"wide_screen_mode": True, "enable_forward": False},
                            "header": {"template": "red", "title": {"tag": "plain_text", "content": "🛡️ 权限或频控拦截"}},
                            "elements": [{"tag": "markdown", "content": str(exc)}],
                        },
                    )

        def _on_card_action(data):
            raw = json.loads(lark.JSON.marshal(data))
            ev = raw.get("event") or raw
            try:
                res = bot.handle_card_action(ev, trusted_ws=True)
                return P2CardActionTriggerResponse({"toast": res["toast"], "card": {"type": "raw", "data": res["card"]}})
            except Exception as exc:
                return P2CardActionTriggerResponse({"toast": {"type": "error", "content": str(exc)[:120]}})

        handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(_on_msg)
            .register_p2_card_action_trigger(_on_card_action)
            .build()
        )
        print("ChatBI Feishu Bidirectional Bot started (WebSocket long-connection mode). Press Ctrl+C to stop.")
        cli = lark.ws.Client(app_id, app_secret, event_handler=handler, log_level=lark.LogLevel.INFO)
        cli.start()
        return

    if args.cmd == "bootstrap-semantics":
        db_path = args.sqlite_db
        if not db_path.exists():
            raise SystemExit(f"SQLite database not found: {db_path}")
        out_path = args.output or (Path("var") / f"{db_path.stem}_auto_semantics.yaml")
        llm = None
        if args.with_llm:
            base = os.getenv("CHATBI_API_BASE") or os.getenv("ENTERPRISE_LLM_API_BASE")
            key = os.getenv("CHATBI_API_KEY") or os.getenv("ENTERPRISE_LLM_API_KEY")
            mname = args.model or os.getenv("CHATBI_STRONG_MODEL") or os.getenv("CHATBI_MODEL") or "qwen4-max"
            if not (base and key):
                raise SystemExit("CHATBI_API_BASE / CHATBI_API_KEY required when --with-llm is enabled")
            llm = HTTPModel(base_url=base, key=key, model=mname)
        boot = AutoSemanticBootstrapper(
            db_path,
            model=llm,
            sample_limit=args.sample_limit,
            enable_llm_hypotheses=bool(args.with_llm),
        )
        doc = boot.bootstrap(save_yaml=out_path)
        print(
            dumps(
                {
                    "database": doc["database"],
                    "version": doc["version"],
                    "output_yaml": str(out_path),
                    "stats": doc["stats"],
                    "composite_joins_preview": (doc.get("composite_joins") or [])[:5],
                    "rejected_hypotheses_sample": (doc.get("rejected_hypotheses") or [])[:5],
                }
            )
        )
        return


if __name__ == "__main__":
    main()
