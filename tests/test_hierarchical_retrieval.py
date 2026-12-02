"""Tests for 4-layer production enterprise retrieval:
Layer 1: Hierarchical Domain/DB Router (eliminates cross-domain same-name table collisions)
Layer 2: Wide Coarse Hybrid Recall + Cross-Encoder Reranker (with graceful degradation)
Layer 3: Verified RSI Implicit FK & Composite-Join Graph Enrichment + FK Closure
Layer 4: Runtime Dynamic Schema Pull safety net (`inspect_schema`)
"""
from __future__ import annotations

from chatbi.context.hybrid_rag import (
    HierarchicalTableRetriever,
    enrich_schema_graph_with_rsi,
    prune_wide_table_columns,
)
from chatbi.contracts import State
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import Catalog
from chatbi.orchestration.tools import Tools


def _multi_domain_graph() -> dict:
    return {
        "entities": {
            "ecom.orders": {
                "db": "ecom",
                "table": "orders",
                "columns": ["order_id", "customer_id", "order_status", "order_date"],
                "ddl": "CREATE TABLE orders (order_id INT, customer_id INT, order_status TEXT, order_date TEXT)",
                "foreign_keys": [],
            },
            "ecom.order_items": {
                "db": "ecom",
                "table": "order_items",
                "columns": ["order_id", "item_id", "product_id", "price"],
                "ddl": "CREATE TABLE order_items (order_id INT, item_id INT, product_id INT, price REAL)",
                "foreign_keys": [],
            },
            "ecom.customers": {
                "db": "ecom",
                "table": "customers",
                "columns": ["customer_id", "region", "vip_tier"],
                "ddl": "CREATE TABLE customers (customer_id INT, region TEXT, vip_tier TEXT)",
                "foreign_keys": [],
            },
            "hr.employees": {
                "db": "hr",
                "table": "employees",
                "columns": ["emp_id", "dept_id", "salary", "hire_date"],
                "ddl": "CREATE TABLE employees (emp_id INT, dept_id INT, salary REAL, hire_date TEXT)",
                "foreign_keys": [],
            },
            "hr.customers": {
                "db": "hr",
                "table": "customers",
                "columns": ["customer_id", "internal_ticket", "dept_id"],
                "ddl": "CREATE TABLE customers (customer_id INT, internal_ticket TEXT, dept_id INT)",
                "foreign_keys": [],
            },
            "finance.invoices": {
                "db": "finance",
                "table": "invoices",
                "columns": ["invoice_id", "customer_id", "tax_amount", "gl_account"],
                "ddl": "CREATE TABLE invoices (invoice_id INT, customer_id INT, tax_amount REAL, gl_account TEXT)",
                "foreign_keys": [],
            },
            "finance.customers": {
                "db": "finance",
                "table": "customers",
                "columns": ["customer_id", "credit_limit", "billing_cycle"],
                "ddl": "CREATE TABLE customers (customer_id INT, credit_limit REAL, billing_cycle TEXT)",
                "foreign_keys": [],
            },
        }
    }


def test_hierarchical_domain_routing_rerank_and_rsi_fk_closure():
    graph = _multi_domain_graph()
    rsi_docs = {
        "ecom": {
            "entities": {
                "order_items": {
                    "foreign_keys": [{"column": "order_id", "target_table": "orders", "target_column": "order_id"}],
                    "top_enums": {},
                },
                "orders": {
                    "foreign_keys": [{"column": "customer_id", "target_table": "customers", "target_column": "customer_id"}],
                    "top_enums": {"order_status": ["delivered(900)", "canceled(50)"]},
                },
            },
            "composite_joins": [],
        }
    }
    enriched = enrich_schema_graph_with_rsi(graph, rsi_docs, federated=True)

    # Custom deterministic reranker that boosts order_items + customers (leaving bridge table `orders` to FK closure!)
    class BridgeTestingReranker:
        reranker_id = "mock:cross-encoder"

        def rerank(self, query: str, documents: list[str], *, top_n: int = 10):
            scored = []
            for idx, doc in enumerate(documents):
                score = 0.1
                if "order_items" in doc:
                    score = 0.99
                elif "vip_tier" in doc:
                    score = 0.95
                scored.append((idx, score))
            scored.sort(key=lambda x: (-x[1], x[0]))
            return scored[:top_n]

    retriever = HierarchicalTableRetriever(enriched, reranker=BridgeTestingReranker())
    res = retriever.retrieve(
        "ecom total item price by vip_tier region",
        top_domains=1,
        coarse_k=10,
        top_k=2,
        use_domain_routing=True,
        use_reranker=True,
        use_fk_closure=True,
        max_fk_bridges=2,
    )

    # Layer 1: routed strictly to ecom (no hr.customers or finance.customers pollution!)
    assert res.routed_domains == ["ecom"]
    assert all(t.startswith("ecom.") for t in res.selected_tables)
    # Layer 2: reranker surfaced order_items + customers
    assert set(res.reranked_tables) == {"ecom.order_items", "ecom.customers"}
    # Layer 3: RSI-verified implicit FK closure automatically bridged `ecom.orders`!
    assert "ecom.orders" in res.fk_bridges_added
    assert {"ecom.order_items", "ecom.orders", "ecom.customers"} <= set(res.selected_tables)


def test_runtime_inspect_schema_dynamic_pull_safety_net(sample_warehouse, tmp_path):
    """Layer 4: even if first-stage retrieval omits a table, runtime inspect_schema pulls it on demand."""
    cat = Catalog()
    db = Database(sample_warehouse, rls_policies=cat.rls_policies, restricted_columns=cat.restricted_columns)
    store = Store(tmp_path / "state.sqlite")
    tools = Tools(db, cat, store)
    st = State(session_id="s_pull", question="check sellers")

    obs = tools.call(st, "inspect_schema", {"table": "sellers"})
    tables_returned = {c["table"] for c in obs["columns"]}
    col_names = {c["column"] for c in obs["columns"]}
    assert tables_returned == {"sellers"}  # targeted pull, zero bloat!
    assert "seller_id" in col_names
    assert "orders" in obs["available_tables"]


def test_rbac_prefiltering_blocks_unauthorized_domains_tables_and_fk_bridges():
    """RBAC Pre-Filtering before L1/L2/L3 prevents slot waste AND blocks FK-bridge privilege escalation."""
    graph = _multi_domain_graph()
    rsi_docs = {
        "ecom": {
            "entities": {
                "order_items": {"foreign_keys": [{"column": "order_id", "target_table": "orders", "target_column": "order_id"}]},
                "orders": {"foreign_keys": [{"column": "customer_id", "target_table": "customers", "target_column": "customer_id"}]},
            },
            "composite_joins": [],
        }
    }
    enriched = enrich_schema_graph_with_rsi(graph, rsi_docs, federated=True)
    ret = HierarchicalTableRetriever(enriched)

    # 1. Domain-level RBAC: user only has access to `ecom` — even asking about HR salary cannot touch `hr`!
    r1 = ret.retrieve(
        "hr employees salary finance invoices",
        top_domains=3,
        top_k=10,
        allowed_domains=["ecom"],
    )
    assert r1.routed_domains == ["ecom"]
    assert r1.rbac_filtered_domains == 2
    assert all(t.startswith("ecom.") for t in r1.selected_tables)

    # 2. Table-level RBAC + FK bridge protection: user lacks access to `ecom.orders`; FK closure must NOT bridge through it!
    r2 = ret.retrieve(
        "ecom order_items price customers vip_tier",
        top_domains=3,
        top_k=10,
        allowed_domains=["ecom"],
        allowed_tables=["ecom.order_items", "ecom.customers"],
        use_fk_closure=True,
    )
    assert "ecom.orders" not in r2.selected_tables
    assert "ecom.orders" not in r2.fk_bridges_added
    assert set(r2.selected_tables) <= {"ecom.order_items", "ecom.customers"}


def test_dynamic_score_cutoff_shrinks_simple_and_expands_complex():
    """Dynamic Score Cutoff keeps simple queries at min_k=5 and lets complex queries expand up to max_k=15."""
    entities = {}
    for i in range(18):
        t = f"tbl_{i:02d}"
        entities[f"dw.{t}"] = {
            "db": "dw",
            "table": t,
            "columns": [f"id_{i}", f"metric_{i}"],
            "ddl": f"CREATE TABLE {t} (id_{i} INT, metric_{i} REAL)",
            "foreign_keys": [],
        }

    class ScoreModeReranker:
        reranker_id = "mock:score-cutoff"

        def __init__(self, scores: list[float]):
            self.scores = scores

        def rerank(self, query: str, documents: list[str], *, top_n: int = 15):
            pairs = [(i, self.scores[i] if i < len(self.scores) else 0.01) for i in range(len(documents))]
            pairs.sort(key=lambda x: (-x[1], x[0]))
            return pairs[:top_n]

    # Simple query: 1 dominant table (0.92), rest < 0.10 -> must truncate cleanly to min_k=5
    simple_scores = [0.92] + [0.05] * 17
    r_simple = HierarchicalTableRetriever({"entities": entities}, reranker=ScoreModeReranker(simple_scores)).retrieve(
        "simple gmv",
        top_k=15,
        dynamic_cutoff=True,
        min_k=5,
        max_k=15,
        score_ratio_threshold=0.25,
        use_fk_closure=False,
    )
    assert r_simple.cutoff_applied is True
    assert len(r_simple.selected_tables) == 5

    # Complex multi-table query: 11 tables score >= 0.30 (>= 0.25 * 0.90) -> expands to 11 tables!
    complex_scores = [0.90] + [0.45] * 10 + [0.05] * 7
    r_complex = HierarchicalTableRetriever({"entities": entities}, reranker=ScoreModeReranker(complex_scores)).retrieve(
        "complex 11-table attribution",
        top_k=15,
        dynamic_cutoff=True,
        min_k=5,
        max_k=15,
        score_ratio_threshold=0.25,
        use_fk_closure=False,
    )
    assert r_complex.cutoff_applied is True
    assert len(r_complex.selected_tables) == 11


def test_wide_table_column_pruning_preserves_anchors_query_cols_and_strips_pii():
    """250-column DWS wide table is pruned to 20 cols while keeping PK/FK, query-relevant cols, and stripping PII."""
    cols = ["order_id", "seller_id", "order_date", "customer_phone", "customer_email"]
    cols += [f"attr_{i:03d}" for i in range(1, 244)]
    cols.insert(180, "freight_value")
    cols.insert(230, "refund_amount")
    assert len(cols) == 250

    meta = {
        "table": "dws_order_wide",
        "columns": cols,
        "primary_key": ["order_id"],
        "foreign_keys": [{"column": "seller_id", "target_table": "sellers"}],
        "ddl": f"CREATE TABLE dws_order_wide ({', '.join(cols)})",
    }
    res = prune_wide_table_columns(
        "calculate total freight_value and refund_amount by seller",
        meta,
        wide_threshold=30,
        keep_top_cols=20,
        restricted_columns=["customer_phone", "customer_email"],
    )

    assert res["pruned"] is True
    assert res["removed_pii_count"] == 2
    assert len(res["kept_columns"]) == 20
    assert res["omitted_col_count"] == 228
    # Structural anchors + buried query columns preserved; PII stripped!
    assert "order_id" in res["kept_columns"]
    assert "seller_id" in res["kept_columns"]
    assert "freight_value" in res["kept_columns"]
    assert "refund_amount" in res["kept_columns"]
    assert "customer_phone" not in res["kept_columns"]
    assert "customer_email" not in res["kept_columns"]
    assert "inspect_schema(table='dws_order_wide')" in res["pruned_ddl"]
