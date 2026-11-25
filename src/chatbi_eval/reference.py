"""PostgreSQL reference SQL transpiler for DuckDB evaluation parity (never exposed to product)."""
from __future__ import annotations

import sqlglot
from sqlglot import exp

NORMALIZER_VERSION = "postgres-to-duckdb-v1-quarter"


def reference_sql(sql: str, dialect: str = "duckdb") -> str:
    if dialect == "postgres":
        return sql
    tree = sqlglot.parse_one(sql, read="postgres")

    def convert(node: exp.Expression) -> exp.Expression:
        if (
            isinstance(node, exp.TimeToStr)
            and isinstance(node.args.get("format"), exp.Literal)
            and node.args["format"].this == "Q"
        ):
            return exp.Cast(
                this=exp.Extract(this=exp.Var(this="QUARTER"), expression=node.this.copy()),
                to=exp.DataType.build("VARCHAR"),
            )
        return node

    return tree.transform(convert).sql(dialect="duckdb")
