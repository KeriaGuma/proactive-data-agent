"""FastAPI application providing SSE real-time reasoning streams, AST RLS isolation, and artifact inspection."""
from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from chatbi.api.auth import PrincipalRegistry
from chatbi.context.embeddings import Embedder, HTTPEmbedder
from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import AnalysisGoal, Plan, StreamEvent, Strict, uid
from chatbi.engine.database import Database, SQLRejected, readonly_sql
from chatbi.engine.storage import Store, dumps
from chatbi.guardrails.semantics import ASSETS_ROOT, Catalog
from chatbi.models import HTTPModel, Model
from chatbi.orchestration.router import AdaptiveOrchestrator
from chatbi.orchestration.skills import SkillRunParams, execute_skill, extract_skill_from_session
from chatbi.orchestration.tools import Tools

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


class ChatStreamRequest(Strict):
    session_id: str = Field(default_factory=lambda: uid("sess"), min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)
    mode: Literal["auto", "agent", "workflow", "investigate"] = "auto"
    goal: AnalysisGoal | None = None
    clarification_id: str | None = None
    request_id: str | None = None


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


def create_app(
    *,
    database_path: str | None = None,
    state_db_path: str | None = None,
    catalog: Catalog | None = None,
    knowledge_dir: Path | None = None,
    model_factory: Callable[[], Model] | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    db_loc = database_path or os.getenv("CHATBI_DATABASE", "var/olist.duckdb")
    st_loc = state_db_path or os.getenv("CHATBI_STATE_DB", "var/state.sqlite")
    cat = catalog or Catalog()
    k_dir = knowledge_dir or (ASSETS_ROOT / "knowledge")
    store = Store(st_loc)
    principals = PrincipalRegistry()

    # Use enterprise embedder only if explicitly supplied; default to deterministic cached embedder
    ent_embedder = embedder
    if ent_embedder is None and os.getenv("ENTERPRISE_EMBEDDING_API_KEY"):
        ent_embedder = HTTPEmbedder(
            base_url=os.getenv("ENTERPRISE_EMBEDDING_API_BASE", "https://api.openai.com/v1"),
            api_key=os.environ["ENTERPRISE_EMBEDDING_API_KEY"],
            model=os.getenv("ENTERPRISE_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    retriever = HybridRetriever(cat, knowledge_dir=k_dir, embedder=ent_embedder, store=store)
    llm_factory = model_factory or _enterprise_model_from_env

    app = FastAPI(title="ChatBI Agent API", version="0.2.0")
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def resolve_principal(x_tenant_principal: str | None):
        try:
            return principals.resolve(x_tenant_principal)
        except KeyError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    def scoped_session_id(principal_id: str, raw_session: str) -> str:
        return f"{principal_id}::{raw_session}"

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/v1/health")
    def health():
        return {
            "status": "ok",
            "version": "0.2.0",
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
        x_tenant_principal: str | None = Header(default="hq_analyst"),
    ):
        principal = resolve_principal(x_tenant_principal)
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

    @app.post("/api/v1/chat/stream")
    async def chat_stream(
        req: ChatStreamRequest,
        x_tenant_principal: str | None = Header(default="hq_analyst"),
    ):
        principal = resolve_principal(x_tenant_principal)
        sid = scoped_session_id(principal.username, req.session_id)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()

        def push_event(ev: StreamEvent) -> None:
            public_ev = ev.model_copy(update={"session_id": req.session_id})
            loop.call_soon_threadsafe(queue.put_nowait, public_ev)

        def worker() -> None:
            try:
                model = llm_factory()
                db = Database(db_loc, tenant_scope=principal.scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
                tools = Tools(db, cat, store, knowledge_dir=k_dir, retriever=retriever, on_event=push_event)
                orchestrator = AdaptiveOrchestrator(model, tools, store, on_event=push_event)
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
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"event: {item.event}\ndata: {dumps(item.model_dump(mode='json'))}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/sessions/{session_id}/artifacts/{artifact_id}")
    def get_artifact(
        session_id: str,
        artifact_id: str,
        offset: int = 0,
        limit: int = 50,
        x_tenant_principal: str | None = Header(default="hq_analyst"),
    ):
        principal = resolve_principal(x_tenant_principal)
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
        x_tenant_principal: str | None = Header(default="hq_analyst"),
    ):
        principal = resolve_principal(x_tenant_principal)
        try:
            readonly_sql(req.corrected_sql, cat.tables, "duckdb")
        except SQLRejected as exc:
            raise HTTPException(status_code=400, detail=f"Invalid corrected_sql: {exc}") from exc
        record = store.add_feedback(
            question=req.question,
            corrected_sql=req.corrected_sql,
            note=req.note,
            principal=principal.username,
            status="approved",
        )
        indexed = retriever.reload_few_shots(store)
        return {"feedback": record, "few_shot_corpus_size": indexed}

    @app.get("/api/v1/feedback")
    def list_feedback():
        return {"examples": store.list_feedback(status="approved", limit=100)}

    @app.post("/api/v1/skills")
    def create_skill(
        req: SaveSkillRequest,
        x_tenant_principal: str | None = Header(default="hq_analyst"),
    ):
        principal = resolve_principal(x_tenant_principal)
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
    def get_skills():
        return {"skills": store.list_skills(limit=50)}

    @app.post("/api/v1/skills/{skill_id}/run")
    def run_saved_skill(
        skill_id: str,
        params: SkillRunParams | None = None,
        x_tenant_principal: str | None = Header(default="hq_analyst"),
    ):
        principal = resolve_principal(x_tenant_principal)
        skill = store.get_skill(skill_id)
        if not skill:
            raise HTTPException(status_code=404, detail=f"Skill not found: {skill_id}")
        db = Database(db_loc, tenant_scope=principal.scope, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
        tools = Tools(db, cat, store, knowledge_dir=k_dir, retriever=retriever)
        try:
            return execute_skill(skill, params or SkillRunParams(), tools, store)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
