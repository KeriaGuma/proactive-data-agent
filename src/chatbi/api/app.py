"""FastAPI application providing SSE real-time reasoning streams, AST RLS isolation, and artifact inspection."""
from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, SecretStr, model_validator

from chatbi.api.auth import Principal, PrincipalRegistry
from chatbi.context.embeddings import Embedder, HTTPEmbedder
from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import AnalysisGoal, Plan, StreamEvent, Strict, uid
from chatbi.engine.database import Database, SQLRejected, readonly_sql
from chatbi.engine.storage import Store, dumps
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.guardrails.sql_ast import effective_guardrail_mode
from chatbi.models import HTTPModel, Model
from chatbi.mcp_server import ChatBIMCPServer
from chatbi.observability import METRICS
from chatbi.notifications.base import NotificationHub
from chatbi.notifications.feishu import FeishuNotifier, build_feishu_briefing_card
from chatbi.notifications.feishu_bot import FeishuBotService, FeishuThreadAskRequest, RateLimitExceeded
from chatbi.ontology.model import AlertActionRequest, BusinessEvent, BusinessOntology, load_ontology
from chatbi.orchestration.router import AdaptiveOrchestrator
from chatbi.orchestration.skills import SkillRunParams, execute_skill, extract_skill_from_session
from chatbi.orchestration.tools import Tools
from chatbi.proactive.briefing import (
    BriefingGenerateRequest,
    BriefingSubscriptionRequest,
    ExecutiveBriefingEngine,
    ShareScope,
    project_briefing_view,
)
from chatbi.proactive.scheduler import ProactiveScheduler
from chatbi.proactive.sentinel import ProactiveSentinel

APP_VERSION = "0.5.0"
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
SESSION_COOKIE = "chatbi_session"
WORKBENCH_CSP = (
    "default-src 'self'; "
    "script-src 'self' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


class LoginRequest(Strict):
    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=256)


class DemoSwitchRequest(Strict):
    principal: str = Field(min_length=1, max_length=64)


class ChatStreamRequest(Strict):
    session_id: str = Field(default_factory=lambda: uid("sess"), min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)
    mode: Literal["auto", "agent", "workflow", "investigate"] = "auto"
    guardrail_mode: Literal["observe", "standard", "strict"] | None = None
    goal: AnalysisGoal | None = None
    clarification_id: str | None = None
    request_id: str | None = None


class ChatResumeRequest(Strict):
    session_id: str = Field(min_length=1, max_length=100)
    run_id: str | None = None
    guardrail_mode: Literal["observe", "standard", "strict"] | None = None


class CompiledPlanRequest(Strict):
    session_id: str = Field(default_factory=lambda: uid("sess"), min_length=1, max_length=100)
    plan: Plan


class FeedbackRequest(Strict):
    question: str = Field(min_length=1, max_length=2000)
    corrected_sql: str = Field(min_length=1, max_length=8000)
    note: str = Field(default="", max_length=1000)


class SaveSkillRequest(Strict):
    session_id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)


class ProactiveScanRequest(Strict):
    force: bool = False
    monitor_ids: list[str] | None = None


class DaemonControlRequest(Strict):
    action: Literal["start", "stop"]
    interval_seconds: int | None = Field(default=None, ge=5, le=86400)


class CreateOntologyEventRequest(Strict):
    name: str = Field(min_length=1, max_length=120)
    start: str
    end: str
    affected_metrics: list[str] = Field(default_factory=lambda: ["*"])
    affected_scopes: list[str] = Field(default_factory=lambda: ["*"])
    expected_direction: Literal["drop", "spike", "both"] = "both"
    suppress_alert: bool = True
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _validate_dates(self) -> CreateOntologyEventRequest:
        s = date.fromisoformat(self.start)
        e = date.fromisoformat(self.end)
        if s > e:
            raise ValueError("start date must be on or before end date")
        return self


def _enterprise_model_from_env() -> Model:
    """Enterprise deployment uses dedicated ENTERPRISE_LLM_* credentials (never personal CLI keys)."""
    key = os.getenv("ENTERPRISE_LLM_API_KEY", "")
    base = os.getenv("ENTERPRISE_LLM_API_BASE", "https://api.openai.com/v1")
    name = os.getenv("ENTERPRISE_LLM_MODEL", "deepseek-chat")
    if not key:
        raise RuntimeError(
            "Enterprise LLM credentials not configured (set ENTERPRISE_LLM_API_KEY for server mode, or use deterministic /api/v1/query/plan)."
        )
    return HTTPModel(base_url=base, key=key, model=name)


def _optional_tier_model_from_env(primary_env: str, fallback_env: str, *, allow_thinking: bool = False) -> Model | None:
    """Resolve optional strong/classifier tier models for task-level routing when using default enterprise credentials."""
    key = os.getenv("ENTERPRISE_LLM_API_KEY", "")
    base = os.getenv("ENTERPRISE_LLM_API_BASE", "https://api.openai.com/v1")
    model_name = (os.getenv(primary_env) or os.getenv(fallback_env) or "").strip()
    if not (key and model_name):
        return None
    thinking_on = allow_thinking and os.getenv("CHATBI_STRONG_THINKING", "1") == "1"
    return HTTPModel(
        base_url=base,
        key=key,
        model=model_name,
        enable_thinking=thinking_on,
        thinking_budget=2048 if thinking_on else None,
    )


def create_app(
    *,
    database_path: str | None = None,
    state_db_path: str | None = None,
    catalog: Catalog | None = None,
    ontology: BusinessOntology | None = None,
    knowledge_dir: Path | None = None,
    model_factory: Callable[[], Model] | None = None,
    embedder: Embedder | None = None,
    enable_watchdog_daemon: bool = False,
    watchdog_interval_seconds: int = 300,
    feishu_webhook_url: str | None = None,
    feishu_verification_token: str | None = None,
    feishu_chat_principals: dict[str, str] | None = None,
    feishu_rate_limit_per_min: int = 10,
    require_signed_auth: bool | None = None,
) -> FastAPI:
    db_loc = database_path or os.getenv("CHATBI_DATABASE", "var/olist.duckdb")
    st_loc = state_db_path or os.getenv("CHATBI_STATE_DB", "var/state.sqlite")
    strict_auth = (
        os.getenv("CHATBI_STRICT_AUTH", "0") == "1"
        if require_signed_auth is None
        else bool(require_signed_auth)
    )
    cat = catalog or Catalog()
    ont = ontology or load_ontology()
    k_dir = knowledge_dir or (ASSETS_ROOT / "knowledge")
    store = Store(st_loc)
    principals = PrincipalRegistry()
    feishu = FeishuNotifier(webhook_url=feishu_webhook_url)
    hub = NotificationHub([feishu])
    ent_embedder = embedder
    if ent_embedder is None and os.getenv("ENTERPRISE_EMBEDDING_API_KEY"):
        ent_embedder = HTTPEmbedder(
            base_url=os.getenv("ENTERPRISE_EMBEDDING_API_BASE", "https://api.openai.com/v1"),
            api_key=os.environ["ENTERPRISE_EMBEDDING_API_KEY"],
            model=os.getenv("ENTERPRISE_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    retriever = HybridRetriever(cat, knowledge_dir=k_dir, embedder=ent_embedder, store=store)
    llm_factory = model_factory or _enterprise_model_from_env

    sentinel = ProactiveSentinel(
        database_path=db_loc,
        store=store,
        catalog=cat,
        ontology=ont,
        principals=principals,
        hub=hub,
        knowledge_dir=k_dir,
        model_factory=llm_factory,
    )
    scheduler = ProactiveScheduler(sentinel, interval_seconds=watchdog_interval_seconds)
    briefing_engine = ExecutiveBriefingEngine(
        database_path=db_loc,
        store=store,
        catalog=cat,
        ontology=ont,
        principals=principals,
        hub=hub,
        model_factory=llm_factory,
    )
    feishu_bot = FeishuBotService(
        database_path=db_loc,
        store=store,
        sentinel=sentinel,
        catalog=cat,
        principals=principals,
        retriever=retriever,
        model_factory=llm_factory,
        verification_token=feishu_verification_token,
        chat_principals=feishu_chat_principals,
        rate_limit_per_min=feishu_rate_limit_per_min,
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if enable_watchdog_daemon or os.getenv("CHATBI_WATCHDOG_DAEMON") == "1":
            scheduler.start()
        try:
            yield
        finally:
            scheduler.stop()

    app = FastAPI(title="ChatBI Proactive Data Agent API", version=APP_VERSION, lifespan=_lifespan)
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", WORKBENCH_CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    def current_principal(
        request: Request,
        authorization: str | None = Header(default=None),
        x_tenant_principal: str | None = Header(default=None),
    ) -> Principal:
        bearer = None
        if authorization and authorization.lower().startswith("bearer "):
            bearer = authorization[7:].strip()
        cookie_tok = request.cookies.get(SESSION_COOKIE)
        signed_tok = bearer or cookie_tok
        if signed_tok:
            verified = principals.resolve_token(signed_tok)
            if verified is None:
                raise HTTPException(status_code=401, detail="Invalid or expired session token")
            return verified
        if strict_auth:
            raise HTTPException(status_code=401, detail="Authentication required (use POST /api/v1/auth/login)")
        try:
            return principals.resolve(x_tenant_principal or "hq_analyst")
        except KeyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
        if principal.role != "admin":
            raise HTTPException(status_code=403, detail=f"Admin role required (current principal: {principal.username})")
        return principal

    def scoped_session_id(principal_id: str, raw_session: str) -> str:
        return f"{principal_id}::{raw_session}"

    def _attach_session_cookie(response: Response, token: str) -> None:
        response.set_cookie(
            SESSION_COOKIE,
            token,
            httponly=True,
            samesite="lax",
            max_age=28_800,
            path="/",
        )

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/v1/auth/login")
    def login(req: LoginRequest, response: Response):
        try:
            principal, token = principals.authenticate(req.username, req.password.get_secret_value())
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        _attach_session_cookie(response, token)
        return {
            "principal": principal.username,
            "display_name": principal.display_name,
            "role": principal.role,
            "scope": principal.scope.model_dump(),
            "token": token,
        }

    @app.post("/api/v1/auth/demo-switch")
    def demo_switch(req: DemoSwitchRequest, response: Response):
        if strict_auth:
            raise HTTPException(status_code=403, detail="Demo role switch is disabled when CHATBI_STRICT_AUTH=1")
        try:
            principal = principals.resolve(req.principal)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        token = principals.issue_token(principal.username)
        _attach_session_cookie(response, token)
        return {
            "principal": principal.username,
            "display_name": principal.display_name,
            "role": principal.role,
            "scope": principal.scope.model_dump(),
            "token": token,
        }

    @app.get("/api/v1/health")
    def health():
        return {
            "status": "ok",
            "version": APP_VERSION,
            "strict_auth": strict_auth,
            "sqlite_journal_mode": store.journal_mode(),
            "semantic_version": cat.version,
            "semantic_hash": cat.hash[:16],
            "hybrid_rag_corpus": {
                "tables": len(retriever.table_ids),
                "metrics": len(retriever.metric_ids),
                "knowledge_chunks": len(retriever.chunk_ids),
                "few_shots": len(retriever.few_shot_ids),
                "embedder": retriever.embedder.model_id,
            },
        }

    @app.get("/api/v1/catalog")
    def get_catalog():
        return {
            "version": cat.version,
            "currency": cat.currency,
            "window": [str(cat.spec.start), str(cat.spec.end)],
            "strict_auth": strict_auth,
            "default_guardrail_mode": os.getenv("CHATBI_GUARDRAIL_MODE", "strict"),
            "metrics": [
                {"id": m["id"], "name": m["name"], "compiled": m["id"] in cat.contracts}
                for m in cat.data["metrics"]
            ],
            "dimensions": list(cat.compiler["dimension_sql"]),
            "principals": principals.list_profiles(),
        }

    @app.post("/api/v1/query/plan")
    def run_compiled_plan(
        req: CompiledPlanRequest,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, req.session_id)
        db = Database(db_loc, tenant_scope=principal.scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
        tools = Tools(db, cat, store, knowledge_dir=k_dir, retriever=retriever)
        from chatbi.contracts import State
        state = store.load(sid) or State(session_id=sid, question=f"plan:{req.plan.metric}")
        try:
            obs = tools.call(state, "execute_sql", {"plan": req.plan.model_dump()})
            store.save(state)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"session_id": req.session_id, "principal": principal.username, **obs}

    @app.get("/api/v1/metrics")
    def prometheus_metrics():
        return Response(content=METRICS.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/api/v1/mcp")
    async def mcp_endpoint(
        request: Request,
        principal: Principal = Depends(current_principal),
    ):
        payload = await request.json()
        db = Database(
            db_loc,
            tenant_scope=principal.scope,
            rls_policies=cat.rls_policies,
            restricted_columns=cat.restricted_columns,
        )
        server = ChatBIMCPServer(
            db=db,
            catalog=cat,
            store=store,
            retriever=retriever,
            ontology=ont,
            knowledge_dir=k_dir,
        )
        resp = server.handle_jsonrpc(payload)
        return resp or {"jsonrpc": "2.0", "result": None}

    @app.post("/api/v1/chat/stream")
    async def chat_stream(
        req: ChatStreamRequest,
        request: Request,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, req.session_id)
        trace_id = request.headers.get("x-trace-id") or uid("trace")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        cancel_event = threading.Event()

        def push_event(ev: StreamEvent) -> None:
            public_ev = ev.model_copy(update={"session_id": req.session_id})
            loop.call_soon_threadsafe(queue.put_nowait, public_ev)

        def worker() -> None:
            try:
                existing = store.load(sid)
                if req.request_id and existing and req.request_id in existing.processed_requests:
                    if existing.final:
                        push_event(
                            StreamEvent(
                                event="completed",
                                session_id=req.session_id,
                                run_id=existing.run_id,
                                data={**existing.final, "idempotent_replay": True},
                            )
                        )
                    elif existing.pending:
                        push_event(
                            StreamEvent(
                                event="awaiting_user",
                                session_id=req.session_id,
                                run_id=existing.run_id,
                                data={**existing.pending, "idempotent_replay": True},
                            )
                        )
                    return

                model = llm_factory()
                use_env_tiers = model_factory is None
                strong_model = (
                    _optional_tier_model_from_env("ENTERPRISE_STRONG_MODEL", "CHATBI_STRONG_MODEL", allow_thinking=True)
                    if use_env_tiers
                    else None
                )
                classifier_model = (
                    _optional_tier_model_from_env("ENTERPRISE_FAST_MODEL", "CHATBI_FAST_MODEL")
                    if use_env_tiers
                    else None
                )
                db = Database(db_loc, tenant_scope=principal.scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
                exec_policy = os.getenv("CHATBI_EXECUTION_POLICY", "cached_planned")
                eff_guardrail = effective_guardrail_mode(os.getenv("CHATBI_GUARDRAIL_MODE", "strict"), req.guardrail_mode)
                tools = Tools(
                    db,
                    cat,
                    store,
                    knowledge_dir=k_dir,
                    retriever=retriever,
                    policy=exec_policy,
                    guardrail_mode=eff_guardrail,
                    on_event=push_event,
                )
                orchestrator = AdaptiveOrchestrator(
                    model,
                    tools,
                    store,
                    strong_model=strong_model,
                    classifier_model=classifier_model,
                    on_event=push_event,
                    cancel_event=cancel_event,
                    trace_id=trace_id,
                )
                orchestrator.handle(
                    sid,
                    req.message,
                    mode=req.mode,
                    goal=req.goal,
                    request_id=req.request_id,
                    clarification_id=req.clarification_id,
                )
            except Exception as exc:
                err_ev = StreamEvent(
                    event="error",
                    session_id=req.session_id,
                    run_id=uid("run"),
                    data={"error": f"{type(exc).__name__}: {str(exc)[:500]}"},
                )
                loop.call_soon_threadsafe(queue.put_nowait, err_ev)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        async def event_generator():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    if item is None:
                        break
                    yield f"event: {item.event}\ndata: {dumps(item.model_dump(mode='json'))}\n\n"
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Trace-Id": trace_id},
        )

    @app.post("/api/v1/chat/resume")
    async def chat_resume(
        req: ChatResumeRequest,
        request: Request,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, req.session_id)
        trace_id = request.headers.get("x-trace-id") or uid("trace")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        cancel_event = threading.Event()

        def push_event(ev: StreamEvent) -> None:
            public_ev = ev.model_copy(update={"session_id": req.session_id})
            loop.call_soon_threadsafe(queue.put_nowait, public_ev)

        def worker() -> None:
            try:
                model = llm_factory()
                use_env_tiers = model_factory is None
                strong_model = (
                    _optional_tier_model_from_env("ENTERPRISE_STRONG_MODEL", "CHATBI_STRONG_MODEL", allow_thinking=True)
                    if use_env_tiers
                    else None
                )
                classifier_model = (
                    _optional_tier_model_from_env("ENTERPRISE_FAST_MODEL", "CHATBI_FAST_MODEL")
                    if use_env_tiers
                    else None
                )
                db = Database(db_loc, tenant_scope=principal.scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
                exec_policy = os.getenv("CHATBI_EXECUTION_POLICY", "cached_planned")
                eff_guardrail = effective_guardrail_mode(os.getenv("CHATBI_GUARDRAIL_MODE", "strict"), req.guardrail_mode)
                tools = Tools(
                    db,
                    cat,
                    store,
                    knowledge_dir=k_dir,
                    retriever=retriever,
                    policy=exec_policy,
                    guardrail_mode=eff_guardrail,
                    on_event=push_event,
                )
                orchestrator = AdaptiveOrchestrator(
                    model,
                    tools,
                    store,
                    strong_model=strong_model,
                    classifier_model=classifier_model,
                    on_event=push_event,
                    cancel_event=cancel_event,
                    trace_id=trace_id,
                )
                orchestrator.resume(sid, run_id=req.run_id)
            except Exception as exc:
                err_ev = StreamEvent(
                    event="error",
                    session_id=req.session_id,
                    run_id=req.run_id or uid("run"),
                    data={"error": f"{type(exc).__name__}: {str(exc)[:500]}"},
                )
                loop.call_soon_threadsafe(queue.put_nowait, err_ev)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        async def event_generator():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    if item is None:
                        break
                    yield f"event: {item.event}\ndata: {dumps(item.model_dump(mode='json'))}\n\n"
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Trace-Id": trace_id},
        )

    @app.get("/api/v1/sessions/{session_id}/checkpoints")
    def list_session_checkpoints(
        session_id: str,
        run_id: str | None = None,
        limit: int = 50,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, session_id)
        return {"session_id": session_id, "checkpoints": store.list_checkpoints(sid, run_id=run_id, limit=limit)}

    @app.get("/api/v1/sessions/{session_id}/traces")
    def list_session_traces(
        session_id: str,
        run_id: str | None = None,
        limit: int = 200,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, session_id)
        return {"session_id": session_id, "spans": store.list_spans(session_id=sid, run_id=run_id, limit=limit)}

    @app.get("/api/v1/sessions/{session_id}/artifacts/{artifact_id}")
    def get_artifact(
        session_id: str,
        artifact_id: str,
        offset: int = 0,
        limit: int = 50,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, session_id)
        try:
            item = store.get(sid, artifact_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if "table" in item:
            tbl = item["table"]
            return {
                "id": artifact_id,
                "kind": item["kind"],
                "columns": tbl["columns"],
                "rows": tbl["rows"][offset : offset + min(limit, 200)],
                "total_rows": len(tbl["rows"]),
                "sql": item.get("sql"),
                "checks": item.get("checks", []),
                "cache_hit": item.get("cache_hit", False),
            }
        return item

    @app.post("/api/v1/feedback")
    def submit_feedback(
        req: FeedbackRequest,
        principal: Principal = Depends(current_principal),
    ):
        try:
            readonly_sql(req.corrected_sql, cat.tables, "duckdb")
        except SQLRejected as exc:
            raise HTTPException(status_code=400, detail=f"Invalid corrected_sql: {exc}") from exc
        # Anti-poisoning gate: restricted regional tenants submit to pending review queue;
        # only admin (hq_analyst) entries or explicit admin approvals enter the global RAG corpus.
        status = "approved" if principal.role == "admin" else "pending_review"
        record = store.add_feedback(
            question=req.question,
            corrected_sql=req.corrected_sql,
            note=req.note,
            principal=principal.username,
            status=status,
        )
        indexed = retriever.reload_few_shots(store) if status == "approved" else len(retriever.few_shot_ids)
        return {"feedback": record, "few_shot_corpus_size": indexed}

    @app.post("/api/v1/feedback/{feedback_id}/approve")
    def approve_feedback_item(
        feedback_id: str,
        _admin: Principal = Depends(require_admin),
    ):
        record = store.approve_feedback(feedback_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Feedback not found: {feedback_id}")
        indexed = retriever.reload_few_shots(store)
        return {"feedback": record, "few_shot_corpus_size": indexed}

    @app.get("/api/v1/feedback")
    def list_feedback(
        status: Literal["approved", "pending_review"] = "approved",
        principal: Principal = Depends(current_principal),
    ):
        if status != "approved" and principal.role != "admin":
            raise HTTPException(status_code=403, detail="Admin role required to inspect pending review queue")
        return {"examples": store.list_feedback(status=status, limit=100)}

    @app.post("/api/v1/skills")
    def create_skill(
        req: SaveSkillRequest,
        principal: Principal = Depends(current_principal),
    ):
        sid = scoped_session_id(principal.username, req.session_id)
        try:
            skill = extract_skill_from_session(
                store,
                sid,
                name=req.name,
                description=req.description,
                owner=principal.username,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"skill": skill}

    @app.get("/api/v1/skills")
    def get_skills(_principal: Principal = Depends(current_principal)):
        return {"skills": store.list_skills(limit=50)}

    @app.post("/api/v1/skills/{skill_id}/run")
    def run_saved_skill(
        skill_id: str,
        params: SkillRunParams | None = None,
        principal: Principal = Depends(current_principal),
    ):
        skill = store.get_skill(skill_id)
        if not skill:
            raise HTTPException(status_code=404, detail=f"Skill not found: {skill_id}")
        db = Database(db_loc, tenant_scope=principal.scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
        tools = Tools(db, cat, store, knowledge_dir=k_dir, retriever=retriever)
        raw_sid = uid("skill_run")
        scoped_sid = scoped_session_id(principal.username, raw_sid)
        try:
            out = execute_skill(skill, params or SkillRunParams(), tools, store, session_id=scoped_sid)
            out["session_id"] = raw_sid
            return out
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Business Ontology & Proactive Watchdog APIs ──

    @app.get("/api/v1/ontology")
    def get_ontology(_principal: Principal = Depends(current_principal)):
        return ont.to_summary(dynamic_events=sentinel.dynamic_events())

    @app.post("/api/v1/ontology/events")
    def create_ontology_event(
        req: CreateOntologyEventRequest,
        _admin: Principal = Depends(require_admin),
    ):
        ev = BusinessEvent(
            id=uid("evt"),
            name=req.name,
            start=req.start,
            end=req.end,
            affected_metrics=req.affected_metrics,
            affected_scopes=req.affected_scopes,
            expected_direction=req.expected_direction,
            suppress_alert=req.suppress_alert,
            note=req.note,
            source="user_feedback",
        )
        sentinel.register_event(ev)
        return {"event": ev.model_dump(mode="json")}

    @app.get("/api/v1/proactive/status")
    def proactive_status(principal: Principal = Depends(current_principal)):
        alerts = store.list_alerts(principal=principal.username, limit=200)
        return {
            **scheduler.status(),
            "ontology_id": ont.id,
            "ontology_hash": ont.hash[:16],
            "feishu_configured": bool(feishu.webhook_url),
            "feishu_mode": "live" if feishu.webhook_url else "dry_run_outbox",
            "alert_counts": {
                "total": len(alerts),
                "open": sum(1 for a in alerts if a["status"] == "open"),
                "suppressed": sum(1 for a in alerts if a["status"] == "suppressed"),
                "acknowledged": sum(1 for a in alerts if a["status"] == "acknowledged"),
                "resolved": sum(1 for a in alerts if a["status"] == "resolved"),
                "false_positive": sum(1 for a in alerts if a["status"] == "false_positive"),
            },
            "recent_runs": store.list_proactive_runs(limit=10) if principal.role == "admin" else [],
        }

    @app.post("/api/v1/proactive/scan")
    def trigger_proactive_scan(
        req: ProactiveScanRequest | None = None,
        principal: Principal = Depends(current_principal),
    ):
        body = req or ProactiveScanRequest()
        # Non-admin tenants may only scan monitors scoped to their own principal
        monitor_ids = body.monitor_ids
        if principal.role != "admin":
            own_ids = [m.id for m in ont.monitors if m.principal == principal.username]
            monitor_ids = [m for m in (monitor_ids or own_ids) if m in own_ids]
        return scheduler.trigger_now(force=body.force, monitor_ids=monitor_ids)

    @app.post("/api/v1/proactive/daemon")
    def control_proactive_daemon(
        req: DaemonControlRequest,
        _admin: Principal = Depends(require_admin),
    ):
        if req.interval_seconds is not None:
            scheduler.interval_seconds = req.interval_seconds
        if req.action == "start":
            scheduler.start()
        else:
            scheduler.stop()
        return scheduler.status()

    @app.get("/api/v1/proactive/alerts")
    def list_proactive_alerts(
        status: str | None = None,
        limit: int = 50,
        principal: Principal = Depends(current_principal),
    ):
        alerts = store.list_alerts(principal=principal.username, status=status, limit=min(limit, 200))
        return {"principal": principal.username, "alerts": alerts}

    @app.post("/api/v1/proactive/alerts/{alert_id}/action")
    def act_on_alert(
        alert_id: str,
        req: AlertActionRequest,
        principal: Principal = Depends(current_principal),
    ):
        try:
            return sentinel.apply_action(alert_id, req, actor_principal=principal.username)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/api/v1/proactive/outbox")
    def list_notification_outbox(
        alert_id: str | None = None,
        limit: int = 30,
        principal: Principal = Depends(current_principal),
    ):
        return {
            "receipts": store.list_outbox(
                alert_id=alert_id,
                principal=principal.username,
                limit=min(limit, 100),
            )
        }

    # ── Phase 1 & 2: Deep Research, Executive Briefings & Bidirectional Feishu Bot APIs ──

    @app.post("/api/v1/proactive/alerts/{alert_id}/deep-research")
    def trigger_alert_deep_research(
        alert_id: str,
        principal: Principal = Depends(current_principal),
    ):
        try:
            return sentinel.run_deep_research(alert_id, actor_principal=principal.username)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/v1/proactive/briefings/generate")
    def generate_executive_briefing(
        req: BriefingGenerateRequest | None = None,
        principal: Principal = Depends(current_principal),
    ):
        body = req or BriefingGenerateRequest()
        view = briefing_engine.generate(body, principal_id=principal.username)
        feishu_card = None
        if body.push_feishu:
            full_rep = store.get_briefing(view["id"]) or view
            feishu_card = build_feishu_briefing_card(full_rep, share_scope=body.share_scope)
            store.save_outbox_receipt(
                {
                    "id": uid("dlv"),
                    "alert_id": view["id"],
                    "channel": "feishu",
                    "target": ont.resolve_channel(principal.scope.allowed_values),
                    "mode": "live" if feishu.webhook_url else "dry_run",
                    "status": "dry_run_recorded",
                    "payload": feishu_card,
                    "created": time.time(),
                }
            )
        return {"report": view, "feishu_card": feishu_card}

    @app.get("/api/v1/proactive/briefings")
    def list_executive_briefings(
        scope: ShareScope = "executive",
        limit: int = 20,
        principal: Principal = Depends(current_principal),
    ):
        raw_list = store.list_briefings(principal=principal.username, limit=min(limit, 50))
        return {
            "principal": principal.username,
            "reports": [project_briefing_view(r, scope) for r in raw_list],
        }

    @app.get("/api/v1/proactive/briefings/{report_id}")
    def get_executive_briefing(
        report_id: str,
        scope: ShareScope = "executive",
        principal: Principal = Depends(current_principal),
    ):
        raw = store.get_briefing(report_id)
        if not raw:
            raise HTTPException(status_code=404, detail=f"Briefing report not found: {report_id}")
        if principal.role != "admin" and raw.get("principal") != principal.username:
            raise HTTPException(status_code=403, detail="无权查看其他租户范围的经营洞察报告")
        full_view = project_briefing_view(raw, scope)
        feishu_card = build_feishu_briefing_card(raw, share_scope=scope)
        return {"report": full_view, "feishu_card": feishu_card}

    @app.post("/api/v1/proactive/subscriptions")
    def create_briefing_subscription(
        req: BriefingSubscriptionRequest,
        principal: Principal = Depends(current_principal),
    ):
        sub = {
            "id": uid("sub"),
            "name": req.name,
            "principal": principal.username,
            "window_policy": req.window_policy,
            "cron_label": req.cron_label,
            "share_scope": req.share_scope,
            "channels": req.channels,
            "enabled": req.enabled,
            "created": time.time(),
        }
        return {"subscription": store.save_subscription(sub)}

    @app.get("/api/v1/proactive/subscriptions")
    def get_briefing_subscriptions(principal: Principal = Depends(current_principal)):
        return {"subscriptions": store.list_subscriptions(principal=principal.username)}

    @app.post("/api/v1/integrations/feishu/events")
    async def feishu_events_webhook(request: Request):
        payload = await request.json()
        try:
            return feishu_bot.handle_event_webhook(payload)
        except RateLimitExceeded as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/feishu/card-action")
    async def feishu_card_action_webhook(
        request: Request,
        principal: Principal = Depends(current_principal),
    ):
        payload = await request.json()
        try:
            # Always bind card actions on HTTP endpoint to the authenticated principal (prevents header spoofing)
            return feishu_bot.handle_card_action(payload, actor_override=principal.username)
        except RateLimitExceeded as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/feishu/thread-ask")
    def feishu_thread_ask(
        req: FeishuThreadAskRequest,
        principal: Principal = Depends(current_principal),
    ):
        try:
            return feishu_bot.answer_thread_question(req, caller_principal=principal.username)
        except RateLimitExceeded as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    return app
