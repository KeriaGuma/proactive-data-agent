"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 Server with full AST RLS/RBAC guardrails."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from chatbi.context.hybrid_rag import HybridRetriever
from chatbi.contracts import State, TenantScope, uid
from chatbi.engine.database import Database
from chatbi.engine.storage import Store, dumps
from chatbi.guardrails.semantics import Catalog
from chatbi.guardrails.sql_ast import (
    GUARDRAIL_MODES,
    effective_guardrail_mode,
    evaluate_guardrail_mode,
    inspect_sql_semantics,
    normalize_guardrail_mode,
)
from chatbi.ontology.model import BusinessOntology, load_ontology
from chatbi.orchestration.tools import Tools
from chatbi.proactive.sentinel import ProactiveSentinel

MCP_PROTOCOL_VERSION = "2024-11-05"


class ChatBIMCPServer:
    """Exposes ChatBI semantic query, AST-guarded SQL, Hybrid RAG, and Proactive Sentinel via MCP."""

    def __init__(
        self,
        *,
        db: Database,
        catalog: Catalog,
        store: Store,
        retriever: HybridRetriever | None = None,
        ontology: BusinessOntology | None = None,
        knowledge_dir: Path | None = None,
        guardrail_mode: str | None = None,
    ):
        self.db = db
        self.catalog = catalog
        self.store = store
        self.retriever = retriever
        self.ontology = ontology or load_ontology()
        self.guardrail_mode = normalize_guardrail_mode(
            guardrail_mode if guardrail_mode is not None else os.getenv("CHATBI_GUARDRAIL_MODE", "strict")
        )
        self.tools = Tools(
            db,
            catalog,
            store,
            knowledge_dir=knowledge_dir,
            retriever=retriever,
            guardrail_mode=self.guardrail_mode,
        )

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "query_semantic_metric",
                "description": (
                    "Deterministic semantic metric compiler (zero 1:N fan-out, AST RLS & Column RBAC enforced). "
                    "Supports metric, start/end dates, dimensions, filters, and limit."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string", "description": "Metric ID from semantic catalog (e.g. gmv, item_sales, orders)."},
                        "start": {"type": "string", "default": "2017-01-01", "description": "Inclusive start date YYYY-MM-DD."},
                        "end": {"type": "string", "default": "2018-09-01", "description": "Exclusive end date YYYY-MM-DD."},
                        "dimensions": {"type": "array", "items": {"type": "string"}, "default": []},
                        "filters": {"type": "object", "additionalProperties": {"type": "string"}, "default": {}},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
                        "descending": {"type": "boolean", "default": True},
                    },
                    "required": ["metric"],
                },
            },
            {
                "name": "validate_sql",
                "description": (
                    "Dry-run SQL firewall check without executing against the warehouse. "
                    "Enforces read-only safety, Column RBAC, AST tenant RLS rewriting, and semantic guardrails "
                    "(1:N Chasm Trap, entity status filters) with line-level diagnostics and suggested fixes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "Read-only SELECT/WITH SQL query to validate."},
                        "question": {"type": "string", "default": "", "description": "Optional business question context."},
                        "mode": {
                            "type": "string",
                            "enum": list(GUARDRAIL_MODES),
                            "description": "Optional rollout mode (cannot downgrade server guardrail policy).",
                        },
                    },
                    "required": ["sql"],
                },
            },
            {
                "name": "execute_readonly_sql",
                "description": (
                    "Execute a read-only SQL query protected by sqlglot AST 1:N Chasm Trap checker, "
                    "zero-copy multi-tenant RLS rewriting, and Column RBAC."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "Read-only SELECT/WITH SQL query."},
                        "question": {"type": "string", "default": "", "description": "Optional business question context."},
                        "mode": {
                            "type": "string",
                            "enum": list(GUARDRAIL_MODES),
                            "description": "Optional rollout mode (cannot downgrade server guardrail policy).",
                        },
                    },
                    "required": ["sql"],
                },
            },
            {
                "name": "search_business_knowledge",
                "description": "Hybrid RAG (BM25 + Vector + RRF + FK graph closure) over schema, metrics, and playbooks.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural language analytics question or business term."},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 4},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "run_proactive_scan",
                "description": "Run L1 zero-LLM-token proactive anomaly scan with ontology calendar suppression and subspace spotlight.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "force": {"type": "boolean", "default": True},
                    },
                },
            },
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "chatbi://semantics/catalog",
                "name": "Semantic Metric Catalog",
                "description": "Governed enterprise metrics, dimensions, and foreign-key schema graph.",
                "mimeType": "application/json",
            },
            {
                "uri": "chatbi://ontology/business",
                "name": "Business Ontology & Event Calendar",
                "description": "Four-layer business ontology including monitors and suppression event calendar.",
                "mimeType": "application/json",
            },
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "chatbi://semantics/catalog":
            payload = {
                "version": self.catalog.version,
                "currency": self.catalog.currency,
                "tenant_scope": self.db.tenant_scope.model_dump(),
                "metrics": [
                    {"id": m["id"], "name": m["name"], "compiled": m["id"] in self.catalog.contracts}
                    for m in self.catalog.data.get("metrics", [])
                ],
                "dimensions": list(self.catalog.compiler.get("dimension_sql", {})),
            }
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": dumps(payload)}]}
        if uri == "chatbi://ontology/business":
            payload = self.ontology.model_dump(mode="json")
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": dumps(payload)}]}
        raise ValueError(f"Unknown MCP resource URI: {uri}")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        session_id = f"mcp:{self.db.tenant_scope.principal}:{uid('sess')}"
        state = State(session_id=session_id, question=f"mcp:{name}")

        if name == "query_semantic_metric":
            plan_args = {
                "metric": arguments["metric"],
                "start": arguments.get("start", "2017-01-01"),
                "end": arguments.get("end", "2018-09-01"),
                "dimensions": arguments.get("dimensions", []),
                "filters": arguments.get("filters", {}),
                "descending": arguments.get("descending", True),
            }
            if arguments.get("limit") is not None:
                plan_args["limit"] = arguments["limit"]
            obs = self.tools.call(state, "execute_sql", {"plan": plan_args})
            return {"content": [{"type": "text", "text": dumps(obs)}], "isError": False}

        if name == "validate_sql":
            sql = str(arguments.get("sql", "")).strip()
            if not sql:
                return {"content": [{"type": "text", "text": "sql parameter is required"}], "isError": True}
            question = str(arguments.get("question", "") or "")
            resolved_mode = effective_guardrail_mode(self.guardrail_mode, arguments.get("mode"))
            try:
                effective_sql, _ = self.db.prepare_sql(sql)
            except Exception as exc:
                payload = {
                    "allowed": False,
                    "security_passed": False,
                    "security_error": f"{type(exc).__name__}: {exc}",
                    "mode": resolved_mode,
                    "principal": self.db.tenant_scope.principal,
                    "blocking": [],
                    "warnings": [],
                    "checks": [],
                }
                return {"content": [{"type": "text", "text": dumps(payload)}], "isError": False}
            checks = inspect_sql_semantics(sql, question, self.db.schema(), None, self.catalog)
            blocking, warnings = evaluate_guardrail_mode(checks, resolved_mode)
            payload = {
                "allowed": len(blocking) == 0,
                "security_passed": True,
                "mode": resolved_mode,
                "principal": self.db.tenant_scope.principal,
                "blocking": blocking,
                "warnings": warnings,
                "checks": checks,
                "rls_rewritten": effective_sql.strip() != sql.strip(),
                "effective_sql": effective_sql,
            }
            return {"content": [{"type": "text", "text": dumps(payload)}], "isError": False}

        if name == "execute_readonly_sql":
            sql = str(arguments.get("sql", "")).strip()
            if not sql:
                return {"content": [{"type": "text", "text": "sql parameter is required"}], "isError": True}
            question = str(arguments.get("question", "") or "")
            if question:
                state.question = question
            resolved_mode = effective_guardrail_mode(self.guardrail_mode, arguments.get("mode"))
            prev_mode = self.tools.guardrail_mode
            self.tools.guardrail_mode = resolved_mode
            try:
                obs = self.tools.call(state, "execute_sql", {"sql": sql})
                return {"content": [{"type": "text", "text": dumps(obs)}], "isError": False}
            except Exception as exc:
                return {
                    "content": [{"type": "text", "text": dumps({"error": f"{type(exc).__name__}: {exc}"})}],
                    "isError": True,
                }
            finally:
                self.tools.guardrail_mode = prev_mode

        if name == "search_business_knowledge":
            query = str(arguments.get("query", "")).strip()
            top_k = int(arguments.get("top_k", 4))
            if self.retriever is None:
                return {"content": [{"type": "text", "text": "Retriever not configured"}], "isError": True}
            bundle = self.retriever.retrieve(query, top_tables=top_k, top_metrics=top_k, top_chunks=top_k)
            payload = {
                "tables": [(t.get("table") or t.get("name")) if isinstance(t, dict) else t for t in bundle.tables],
                "metrics": [(m.get("id") or m.get("name")) if isinstance(m, dict) else m for m in bundle.metrics],
                "knowledge_chunks": bundle.knowledge_chunks,
                "retrieval_trace": bundle.retrieval_trace,
            }
            return {"content": [{"type": "text", "text": dumps(payload)}], "isError": False}

        if name == "run_proactive_scan":
            sentinel = ProactiveSentinel(self.db, self.catalog, self.store, self.ontology)
            result = sentinel.run_scan(
                principal=self.db.tenant_scope.principal,
                force=bool(arguments.get("force", True)),
            )
            return {"content": [{"type": "text", "text": dumps(result)}], "isError": False}

        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single MCP JSON-RPC 2.0 request dict and return the response dict (or None for notifications)."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "chatbi-data-agent", "version": "0.5.0"},
                }
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                result = self.call_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                result = self.read_resource(str(params.get("uri", "")))
            elif method == "ping":
                result = {}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

    def serve_stdio(self) -> None:  # pragma: no cover - interactive stdio loop
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_jsonrpc(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def build_mcp_server_for_scope(
    *,
    database_path: str | Path,
    state_db_path: str | Path,
    tenant_scope: TenantScope | None = None,
    catalog: Catalog | None = None,
    retriever: HybridRetriever | None = None,
    ontology: BusinessOntology | None = None,
    guardrail_mode: str | None = None,
) -> ChatBIMCPServer:
    cat = catalog or Catalog()
    store = Store(state_db_path)
    scope = tenant_scope or TenantScope()
    db = Database(
        database_path,
        tenant_scope=scope,
        rls_policies=cat.rls_policies,
        restricted_columns=cat.restricted_columns,
    )
    return ChatBIMCPServer(
        db=db,
        catalog=cat,
        store=store,
        retriever=retriever,
        ontology=ontology,
        guardrail_mode=guardrail_mode,
    )
