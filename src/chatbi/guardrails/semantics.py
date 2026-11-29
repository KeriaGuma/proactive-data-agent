"""Declarative semantic catalog and grain-safe SQL compiler."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlglot import exp

from chatbi.contracts import Check, Plan
from chatbi.engine.database import readonly_sql

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ASSETS_ROOT = PROJECT_ROOT / "assets"


@dataclass(frozen=True)
class CustomerSpec:
    id: str
    name: str
    currency: str
    start: date
    end: date


class Catalog:
    """Loads metric definitions, SQL compilation contracts, and relational schema graph metadata."""

    def __init__(
        self,
        semantic_path: Path | None = None,
        compiler_path: Path | None = None,
    ):
        self.semantic_path = semantic_path or (ASSETS_ROOT / "semantics/olist_semantics.yaml")
        self.compiler_path = compiler_path or (ASSETS_ROOT / "semantics/olist_compiler.yaml")
        sem_bytes = self.semantic_path.read_bytes()
        comp_bytes = self.compiler_path.read_bytes()
        self.hash = hashlib.sha256(sem_bytes + b"\n---\n" + comp_bytes).hexdigest()
        self.data: dict[str, Any] = yaml.safe_load(sem_bytes)
        self.compiler: dict[str, Any] = yaml.safe_load(comp_bytes)

        cs = self.compiler.get("customer_spec", {})
        self.spec = CustomerSpec(
            id=cs.get("id", "olist_enterprise"),
            name=cs.get("name", "Olist E-Commerce Analytics"),
            currency=cs.get("currency", "BRL"),
            start=date.fromisoformat(cs.get("start", "2017-01-01")),
            end=date.fromisoformat(cs.get("end", "2018-09-01")),
        )
        self.identity = {"id": self.spec.id, "name": self.spec.name, "sha256": self.hash[:16]}
        self.tables = set(self.compiler["tables"])
        self.metrics = {m["id"]: m for m in self.data["metrics"]}
        self.contracts = dict(self.data["contracts"])
        self.version = self.data["contract_version"]
        self.additive_metrics = set(self.compiler["additive_metrics"]) & self.contracts.keys()
        self.integer_metrics = set(self.compiler["integer_metrics"])
        self.dimension_ids = {d: d for d in self.compiler["dimension_sql"]}
        self.dimension_ids.update(self.compiler.get("dimension_aliases", {}))
        self.currency = self.spec.currency
        self.schema_graph: dict[str, Any] = self.data.get("schema_graph", {})
        self.rls_policies: dict[str, dict[str, str]] = self.schema_graph.get("rls_policies", {})
        self.restricted_columns: dict[str, list[str]] = self.schema_graph.get("restricted_columns", {})

    def normalize(self, plan):
        updates = {}
        if "version" not in plan.model_fields_set:
            updates["version"] = self.version
        if hasattr(plan, "start") and "start" not in plan.model_fields_set:
            updates["start"] = str(self.spec.start)
        if hasattr(plan, "end") and "end" not in plan.model_fields_set:
            updates["end"] = str(self.spec.end)
        return plan.model_copy(update=updates)

    def metric_unit(self, metric: str) -> str:
        unit = self.contracts.get(metric, {}).get("unit") or self.compiler.get("metric_units", {}).get(metric)
        if not unit:
            raise ValueError(f"semantic_contract: 指标 {metric} 未登记单位")
        return unit.replace("currency", self.currency)

    def dimension_values(self, dimension: str) -> set[str] | None:
        dictionary = self.compiler.get("dimension_dictionaries", {}).get(dimension)
        return set(self.data["dimensions"][dictionary]) if dictionary else None

    def context(self, structured: bool = True) -> dict:
        cutoff = str(self.spec.end - timedelta(days=1))
        payload = {
            "version": self.version,
            "sha256": self.hash,
            "meta": {
                **self.data["meta"],
                "currency": self.currency,
                "data_cutoff": cutoff,
                "effective_window": [str(self.spec.start), cutoff],
            },
            "rules": self.data["rules"],
            "metrics": list(self.metrics.values()),
            "ambiguous_terms": self.data["ambiguous_terms"],
            "contracts": self.contracts,
            "supported_dimensions": list(self.compiler["dimension_sql"]),
            "dimensions": self.data["dimensions"],
        }
        return payload if structured else {"text": yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)}

    def compact_context(self, *, include_sql: bool = False) -> dict:
        """Deduplicated static semantic catalog for cached_planned: preserves all business facts without duplicate SQL."""
        cutoff = str(self.spec.end - timedelta(days=1))
        metrics = []
        for m in self.metrics.values():
            entry: dict[str, Any] = {"id": m["id"], "name": m["name"], "definition": m["definition"]}
            if m.get("aliases"):
                entry["aliases"] = m["aliases"]
            spec = self.contracts.get(m["id"])
            if spec:
                entry["dimensions"] = spec["dimensions"]
                entry["grain_note"] = spec["grain_note"]
            if include_sql and m.get("sql"):
                entry["sql"] = m["sql"]
            metrics.append(entry)
        dims: dict[str, Any] = {}
        for k, v in self.data.get("dimensions", {}).items():
            if isinstance(v, dict) and len(v) > 10 and all(len(str(x)) <= 3 for x in v.keys()):
                dims[k] = ",".join(v.keys())
            else:
                dims[k] = v
        return {
            "version": self.version,
            "sha256": self.hash,
            "meta": {
                **self.data["meta"],
                "currency": self.currency,
                "data_cutoff": cutoff,
                "effective_window": [str(self.spec.start), cutoff],
            },
            "customer": self.identity,
            "rules": self.data["rules"],
            "metrics": metrics,
            "ambiguous_terms": self.data["ambiguous_terms"],
            "dimensions": dims,
            "supported_dimensions": list(self.compiler["dimension_sql"]),
        }

    def check(self, plan: Plan) -> list[Check]:
        plan = self.normalize(plan)
        checks: list[Check] = []
        if plan.version != self.version:
            return [Check(name="version", status="failed", detail="指标版本已变更，须重新解析和计算")]
        if plan.metric not in self.contracts:
            return [Check(name="coverage", status="not_covered", detail=f"指标 {plan.metric} 尚未进入结构化编译范围")]
        spec = self.contracts[plan.metric]
        try:
            start, end = date.fromisoformat(plan.start), date.fromisoformat(plan.end)
            if start >= end:
                raise ValueError("开始日应早于结束日（结束日不含）")
            if start < self.spec.start or end > self.spec.end:
                raise ValueError(f"超出已认证数据窗口 {self.spec.start} 至 {self.spec.end - timedelta(days=1)}")
        except ValueError as e:
            checks.append(Check(name="time_range", status="failed", detail=str(e)))
        if len(set(plan.dimensions)) != len(plan.dimensions):
            checks.append(Check(name="dimensions", status="failed", detail="分组维度不能重复"))
        unsupported = (set(plan.dimensions) | set(plan.filters)) - set(spec["dimensions"])
        if unsupported:
            checks.append(Check(name="dimensions", status="not_covered", detail="未定义的指标维度组合: " + ",".join(sorted(unsupported))))
        columns = [*plan.dimensions, plan.metric]
        aliases = [plan.aliases.get(c, c) for c in columns]
        if set(plan.aliases) - set(columns) or any(not a.strip() or len(a) > 64 for a in aliases) or len(set(aliases)) != len(aliases):
            checks.append(Check(name="output_aliases", status="failed", detail="列别名只能重命名输出列且不能重复或为空"))
        checks.append(Check(name="grain", status="passed", detail=spec["grain_note"]))
        return checks

    def compile(self, plan: Plan) -> tuple[str, list[Check]]:
        plan = self.normalize(plan)
        checks = self.check(plan)
        if any(c.status != "passed" for c in checks):
            raise ValueError("; ".join(c.detail for c in checks if c.status != "passed"))
        spec = self.contracts[plan.metric]
        base = spec["base"]
        joins: list[str] = []
        dims = set(plan.dimensions) | set(plan.filters)
        for dimension in self.compiler["dimension_sql"]:
            if dimension in dims:
                joins.extend(self.compiler["dimension_joins"].get(dimension, []))
        joins.extend(self.compiler["metric_joins"].get(plan.metric, []))
        joins = list(dict.fromkeys(joins))
        time_col = spec["time"]
        expressions = {k: v.replace("{time}", time_col) for k, v in self.compiler["dimension_sql"].items()}

        def literal(val: str) -> str:
            return exp.Literal.string(val).sql()

        def alias(name: str) -> str:
            return exp.Identifier(this=plan.aliases.get(name, name), quoted=True).sql()

        conditions = [spec["where"], f"{time_col} >= {literal(plan.start)}", f"{time_col} < {literal(plan.end)}"]
        for key, val in plan.filters.items():
            conditions.append(f"{expressions[key]} = {literal(val)}")
        projections = [f"{expressions[d]} AS {alias(d)}" for d in plan.dimensions]
        projections.append(f"{spec['expression']} AS {alias(plan.metric)}")
        sql = "SELECT " + ", ".join(projections) + " FROM " + base + (" " + " ".join(joins) if joins else "")
        sql += " WHERE " + " AND ".join(f"({c})" for c in conditions)
        if plan.dimensions:
            group_pos = ",".join(str(i + 1) for i in range(len(plan.dimensions)))
            sql += f" GROUP BY {group_pos}"
            if plan.descending:
                sql += f" ORDER BY {alias(plan.metric)} DESC NULLS LAST, {group_pos}"
            else:
                sql += f" ORDER BY {group_pos}"
        if plan.limit:
            sql += f" LIMIT {plan.limit}"
        readonly_sql(sql, self.tables)
        return sql, checks
