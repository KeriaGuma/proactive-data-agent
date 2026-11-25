"""Guardrails subpackage: semantic SQL compiler, two-period comparison, declarative AST checks, and output contracts."""
from chatbi.guardrails.comparison import compile_comparison
from chatbi.guardrails.output import (
    DIMENSION_IDS,
    DIMENSIONS,
    bind_plan,
    bind_requirements,
    deliver,
    delivery_plan,
    explicit_output,
    metric_identity,
    proposed_bindings,
    query_scope,
    validate_bindings,
    validate_plan,
)
from chatbi.guardrails.semantics import ASSETS_ROOT, PROJECT_ROOT, Catalog
from chatbi.guardrails.sql_ast import inspect_sql_semantics

__all__ = [
    "ASSETS_ROOT",
    "Catalog",
    "DIMENSIONS",
    "DIMENSION_IDS",
    "PROJECT_ROOT",
    "bind_plan",
    "bind_requirements",
    "compile_comparison",
    "deliver",
    "delivery_plan",
    "explicit_output",
    "inspect_sql_semantics",
    "metric_identity",
    "proposed_bindings",
    "query_scope",
    "validate_bindings",
    "validate_plan",
]
