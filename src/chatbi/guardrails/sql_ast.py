"""Declarative sqlglot AST semantic guardrails across CTEs, subqueries, and grouped queries.

Unlike ad-hoc benchmark heuristics, all rules are driven by relational grain metadata in
`schema_graph` (1:N fact tables, parent keys, and mandatory entity status predicates).
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Literal

import sqlglot
from sqlglot import exp

from chatbi.contracts import Plan

GuardrailMode = Literal["observe", "standard", "strict"]
GUARDRAIL_MODES: tuple[GuardrailMode, ...] = ("observe", "standard", "strict")
_MODE_RANK: dict[str, int] = {"observe": 0, "standard": 1, "strict": 2}


def normalize_guardrail_mode(mode: str | None, default: GuardrailMode = "strict") -> GuardrailMode:
    val = (mode or default).strip().lower()
    if val not in _MODE_RANK:
        raise ValueError(f"未知护栏灰度模式: {mode!r}，可选值: {', '.join(GUARDRAIL_MODES)}")
    return val  # type: ignore[return-value]


def effective_guardrail_mode(server_mode: str, requested_mode: str | None = None) -> GuardrailMode:
    """Resolve effective mode while preventing external callers from downgrading server policy."""
    base = normalize_guardrail_mode(server_mode)
    if not requested_mode:
        return base
    req = normalize_guardrail_mode(requested_mode)
    return req if _MODE_RANK[req] >= _MODE_RANK[base] else base


def evaluate_guardrail_mode(
    checks: list[dict[str, Any]],
    mode: str = "strict",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition failed semantic checks into (blocking, warnings) according to rollout mode."""
    resolved = normalize_guardrail_mode(mode)
    failed = [c for c in checks if c.get("status") == "failed"]
    if not failed:
        return [], []
    if resolved == "observe":
        return [], failed
    if resolved == "standard":
        blocking = [c for c in failed if c.get("severity", "hard") == "hard"]
        warnings = [c for c in failed if c.get("severity", "hard") != "hard"]
        return blocking, warnings
    return failed, []


def format_guardrail_error(blocking: list[dict[str, Any]]) -> str:
    """Format blocking AST checks with scope, line number, and minimal suggested fix for Agent self-repair."""
    parts: list[str] = []
    for c in blocking:
        loc = c.get("location") or {}
        loc_tags: list[str] = []
        if loc.get("scope"):
            loc_tags.append(f"scope={loc['scope']}")
        if loc.get("line"):
            loc_tags.append(f"line {loc['line']}")
        loc_prefix = f"[{', '.join(loc_tags)}] " if loc_tags else ""
        fix_suffix = f" | 建议修复: {c['suggested_fix']}" if c.get("suggested_fix") else ""
        parts.append(f"{c['name']}: {loc_prefix}{c['detail']}{fix_suffix}")
    return "; ".join(parts)


def _select_scope_name(select: exp.Select) -> str:
    parent = select.parent
    while parent is not None:
        if isinstance(parent, exp.CTE):
            return parent.alias_or_name or "cte"
        if isinstance(parent, exp.Subquery):
            return parent.alias_or_name or "subquery"
        parent = parent.parent
    return "main_query"


def _find_line(sql: str, tokens: list[str], *, scope_hint: str | None = None) -> int | None:
    lines = sql.splitlines()
    if not lines:
        return None
    start_idx = 0
    if scope_hint and scope_hint not in {"main_query", "cte", "subquery"}:
        pat = re.compile(rf"\b{re.escape(scope_hint)}\b", re.IGNORECASE)
        for idx, line in enumerate(lines):
            if pat.search(line):
                start_idx = idx
                break
    cleaned = [t for t in tokens if t]
    if not cleaned:
        return start_idx + 1
    patterns = [re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE) for tok in cleaned]
    # Prefer a line matching a JOIN/FROM/WHERE clause with one of the target tokens
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        if any(p.search(line) for p in patterns) and re.search(r"\b(JOIN|FROM|WHERE)\b", line, re.IGNORECASE):
            return idx + 1
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        if any(p.search(line) for p in patterns):
            return idx + 1
    return start_idx + 1


def _snippet(node: exp.Expression, dialect: str = "duckdb", max_len: int = 140) -> str:
    text = " ".join(node.sql(dialect=dialect).split())
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _unwrap(node: exp.Expression | None) -> exp.Expression | None:
    while isinstance(node, (exp.Cast, exp.Paren)):
        node = node.this
    return node


def _col_name(node: exp.Expression | None) -> str | None:
    node = _unwrap(node)
    return node.name if isinstance(node, exp.Column) else None


def _lit_str(node: exp.Expression | None) -> str | None:
    node = _unwrap(node)
    return str(node.this) if isinstance(node, exp.Literal) else None


def _conjuncts(node: exp.Expression | None) -> list[exp.Expression]:
    if node is None:
        return []
    if isinstance(node, exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node]


def _direct_tables_in_select(select: exp.Select) -> list[exp.Table]:
    """Return tables referenced directly in this SELECT's FROM and JOIN clauses (not nested subqueries)."""
    tables: list[exp.Table] = []
    from_clause = select.args.get("from_")
    if from_clause and isinstance(from_clause.this, exp.Table):
        tables.append(from_clause.this)
    for join in select.args.get("joins", []):
        if isinstance(join.this, exp.Table):
            tables.append(join.this)
    return tables


def _select_predicates(select: exp.Select) -> list[exp.Expression]:
    atoms: list[exp.Expression] = []
    where = select.args.get("where")
    if where:
        atoms.extend(_conjuncts(where.this))
    for join in select.args.get("joins", []):
        if not join.args.get("side"):
            atoms.extend(_conjuncts(join.args.get("on")))
    return atoms


def _direct_source_metas(
    select: exp.Select,
    entities: dict[str, Any],
    cte_meta: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Return (source_name, grain_meta) for direct tables and derived subqueries in FROM/JOIN."""
    sources: list[tuple[str, dict[str, Any]]] = []
    candidates: list[exp.Expression] = []
    from_clause = select.args.get("from_")
    if from_clause and from_clause.this is not None:
        candidates.append(from_clause.this)
    for join in select.args.get("joins", []):
        if join.this is not None:
            candidates.append(join.this)

    for node in candidates:
        if isinstance(node, exp.Table):
            meta = entities.get(node.name) or cte_meta.get(node.name)
            if meta:
                sources.append((node.name, meta))
        elif isinstance(node, exp.Subquery) and isinstance(node.this, exp.Select):
            sub_name = node.alias_or_name or "_derived"
            sub_meta = _infer_select_grain(node.this, entities, cte_meta, default_origin=sub_name)
            sources.append((sub_name, sub_meta))
    return sources


def _infer_select_grain(
    body: exp.Select,
    entities: dict[str, Any],
    cte_meta: dict[str, dict[str, Any]],
    *,
    default_origin: str = "_subquery",
) -> dict[str, Any]:
    group = body.args.get("group")
    grouped_cols = {c.name for c in group.find_all(exp.Column)} if group else set()
    distinct_node = body.args.get("distinct")
    distinct_on = distinct_node.args.get("on") if isinstance(distinct_node, exp.Distinct) else None
    distinct_on_cols = {c.name for c in distinct_on.find_all(exp.Column)} if distinct_on else set()

    unagg_facts: list[tuple[str, dict[str, Any]]] = []
    for sname, emeta in _direct_source_metas(body, entities, cte_meta):
        if emeta.get("already_fanned_out"):
            return {
                "one_to_many_fact": True,
                "already_fanned_out": True,
                "parent_entity": emeta.get("parent_entity") or "root",
                "joined_facts": emeta.get("joined_facts", [sname]),
            }
        if emeta.get("one_to_many_fact"):
            pkey = emeta.get("parent_key")
            if pkey and (grouped_cols == {pkey} or distinct_on_cols == {pkey}):
                continue  # Properly pre-aggregated or DISTINCT ON(parent_key) to parent entity grain!
            unagg_facts.append((sname, emeta))

    if len(unagg_facts) >= 2:
        by_parent: dict[str, list[str]] = {}
        for sname, emeta in unagg_facts:
            parent = emeta.get("parent_entity") or "root"
            origin = emeta.get("origin", sname)
            if origin not in by_parent.setdefault(parent, []):
                by_parent[parent].append(origin)
        for parent, origins in by_parent.items():
            if len(origins) >= 2:
                return {
                    "one_to_many_fact": True,
                    "already_fanned_out": True,
                    "parent_entity": parent,
                    "joined_facts": origins,
                }
    if len(unagg_facts) == 1:
        sname, emeta = unagg_facts[0]
        return {
            "one_to_many_fact": True,
            "parent_entity": emeta.get("parent_entity"),
            "parent_key": emeta.get("parent_key"),
            "origin": emeta.get("origin", sname or default_origin),
        }
    return {"one_to_many_fact": False}


def _cte_grain_map(tree: exp.Expression, entities: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Infer whether a CTE remains an unaggregated 1:N fact stream, pre-aggregated, or already fanned out."""
    cte_meta: dict[str, dict[str, Any]] = {}
    for cte in tree.find_all(exp.CTE):
        name = cte.alias_or_name
        body = cte.this
        if not isinstance(body, exp.Select):
            continue
        cte_meta[name] = _infer_select_grain(body, entities, cte_meta, default_origin=name)
    return cte_meta


def _has_row_sensitive_agg(select: exp.Select) -> bool:
    """Return True if SELECT computes SUM, AVG, or non-DISTINCT COUNT sensitive to join fan-out."""
    for proj in select.selects:
        if list(proj.find_all(exp.Sum, exp.Avg)):
            return True
        for cnt in proj.find_all(exp.Count):
            if not isinstance(cnt.this, exp.Distinct) and not cnt.args.get("distinct"):
                return True
    return False


_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_VOLATILE_CLOCK_NAMES = frozenset({"now", "today", "getdate", "current_date", "current_timestamp", "localtime", "localtimestamp"})
_YEARLESS_PARTS = frozenset({"month", "quarter", "week", "doy"})
_YEAR_PARTS = frozenset({"year", "isoyear"})


def _resolve_group_expr(select: exp.Select, item: exp.Expression) -> exp.Expression:
    """Resolve GROUP BY ordinal (1-based) or SELECT alias back to the underlying projection expression."""
    selections = select.selects
    if isinstance(item, exp.Literal) and item.is_int:
        idx = int(item.this) - 1
        if 0 <= idx < len(selections):
            proj = selections[idx]
            return proj.this if isinstance(proj, exp.Alias) else proj
    if isinstance(item, exp.Column) and not item.table:
        for proj in selections:
            if isinstance(proj, exp.Alias) and proj.alias.lower() == item.name.lower():
                return proj.this
    return item


def _is_yearless_period_expr(expr: exp.Expression) -> bool:
    """Return True if expression extracts month/quarter/week WITHOUT retaining year (e.g. MONTH(ts), '%m')."""
    node = _unwrap(expr)
    if node is None:
        return False
    if isinstance(node, (exp.Month, exp.Quarter, exp.Week)):
        return True
    if isinstance(node, exp.Extract):
        part = str(node.this or "").strip().strip("'\"").lower()
        return part in _YEARLESS_PARTS
    if isinstance(node, exp.Anonymous) and node.name.lower() == "date_part":
        args = node.expressions or []
        if args and (_lit_str(args[0]) or "").lower() in _YEARLESS_PARTS:
            return True
    if isinstance(node, exp.TimeToStr):
        fmt = _lit_str(node.args.get("format")) or ""
        has_year = any(tok in fmt for tok in ("%Y", "%y", "%G", "%g"))
        has_subyear = any(tok in fmt for tok in ("%m", "%b", "%B", "%W", "%U", "%V", "%j"))
        return has_subyear and not has_year
    if isinstance(node, exp.ToChar):
        fmt = (_lit_str(node.args.get("format")) or "").upper()
        has_year = "YY" in fmt
        has_subyear = any(tok in fmt for tok in ("MM", "MON", "Q", "WW", "IW"))
        return has_subyear and not has_year
    return False


def _has_year_dimension_expr(expr: exp.Expression) -> bool:
    """Return True if expression retains calendar year (e.g. YEAR(ts), '%Y-%m', DATE_TRUNC)."""
    node = _unwrap(expr)
    if node is None:
        return False
    if isinstance(node, (exp.Year, exp.DateTrunc, exp.TimestampTrunc)):
        return True
    if isinstance(node, exp.Extract):
        part = str(node.this or "").strip().strip("'\"").lower()
        return part in _YEAR_PARTS
    if isinstance(node, exp.Anonymous) and node.name.lower() == "date_part":
        args = node.expressions or []
        if args and (_lit_str(args[0]) or "").lower() in _YEAR_PARTS:
            return True
    if isinstance(node, exp.TimeToStr):
        fmt = _lit_str(node.args.get("format")) or ""
        return any(tok in fmt for tok in ("%Y", "%y", "%G", "%g"))
    if isinstance(node, exp.ToChar):
        fmt = (_lit_str(node.args.get("format")) or "").upper()
        return "YY" in fmt
    return False


def _parse_iso_date_prefix(val: str | None) -> date | None:
    if not val:
        return None
    m = _ISO_DATE_PREFIX_RE.match(val.strip())
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


def _bounded_to_single_year(tree: exp.Expression) -> bool:
    """Check whether predicates in the query restrict time filters to a single calendar year."""
    lows: list[date] = []
    highs_incl: list[date] = []
    for sel in tree.find_all(exp.Select):
        for atom in _select_predicates(sel):
            # Explicit YEAR(col) = 2018 / strftime(col, '%Y') = '2018'
            if isinstance(atom, exp.EQ):
                if _has_year_dimension_expr(atom.this) and _lit_str(atom.expression):
                    return True
                if _has_year_dimension_expr(atom.expression) and _lit_str(atom.this):
                    return True
            if isinstance(atom, exp.Between):
                lo = _parse_iso_date_prefix(_lit_str(atom.args.get("low")))
                hi = _parse_iso_date_prefix(_lit_str(atom.args.get("high")))
                if lo and hi:
                    lows.append(lo)
                    highs_incl.append(hi)
            elif isinstance(atom, (exp.GTE, exp.GT)):
                d = _parse_iso_date_prefix(_lit_str(atom.expression))
                if d:
                    lows.append(d)
            elif isinstance(atom, exp.LT):
                raw = _lit_str(atom.expression)
                d = _parse_iso_date_prefix(raw)
                if d:
                    # Exclusive '< 2019-01-01' covers up to 2018-12-31
                    highs_incl.append(d - timedelta(days=1) if raw and len(raw.strip()) == 10 else d)
            elif isinstance(atom, exp.LTE):
                d = _parse_iso_date_prefix(_lit_str(atom.expression))
                if d:
                    highs_incl.append(d)
    if lows and highs_incl:
        return max(lows).year == min(highs_incl).year
    return False


def _is_cast_to_date(expr: exp.Expression | None) -> bool:
    if isinstance(expr, exp.Cast):
        return str(expr.to).strip().upper() == "DATE"
    return False


def _status_excluded_in_atoms(atoms: list[exp.Expression], col_name: str) -> tuple[set[str], bool]:
    excluded: set[str] = set()
    mentioned = False
    for atom in atoms:
        for c in atom.find_all(exp.Column):
            if c.name == col_name:
                mentioned = True
        if isinstance(atom, exp.Not) and isinstance(atom.this, exp.In) and _col_name(atom.this.this) == col_name:
            excluded.update(v for e in atom.this.expressions if (v := _lit_str(e)) is not None)
        elif isinstance(atom, exp.NEQ) and _col_name(atom.this) == col_name:
            if (v := _lit_str(atom.expression)) is not None:
                excluded.add(v)
        elif isinstance(atom, exp.EQ) and _col_name(atom.this) == col_name:
            val = _lit_str(atom.expression)
            if val and val not in {"canceled", "unavailable"}:
                excluded.update({"canceled", "unavailable"})
    return excluded, mentioned


def inspect_sql_semantics(
    sql: str,
    question: str,
    schema: list[dict],
    contract: Plan | None = None,
    catalog=None,
) -> list[dict[str, Any]]:
    """Perform general AST-level grain fan-out and mandatory entity filter checks across all scopes."""
    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        status: str,
        detail: str,
        *,
        severity: Literal["hard", "soft"] | None = None,
        location: dict[str, Any] | None = None,
        suggested_fix: str | None = None,
    ) -> None:
        item: dict[str, Any] = {"name": name, "status": status, "detail": detail}
        if severity is not None:
            item["severity"] = severity
        if location is not None:
            item["location"] = location
        if suggested_fix is not None:
            item["suggested_fix"] = suggested_fix
        checks.append(item)

    dialect = "duckdb"
    tree = sqlglot.parse_one(sql, read=dialect)
    schema_graph = catalog.schema_graph if catalog is not None else {}
    entities: dict[str, Any] = schema_graph.get("entities", {})

    if contract is not None and catalog is not None:
        for c in catalog.check(contract):
            if c.name in {"version", "time_range"} and c.status == "failed":
                add(f"contract_{c.name}", "failed", c.detail, severity="hard")

    # 1. Recursive Chasm-Trap / 1:N Multi-Fact Fan-Out Check across every SELECT scope (CTEs + subqueries + outer)
    cte_map = _cte_grain_map(tree, entities)
    fanout_detected = False
    for select in tree.find_all(exp.Select):
        source_metas = _direct_source_metas(select, entities, cte_map)
        unagg_by_parent: dict[str, list[str]] = {}
        parent_key_by_parent: dict[str, str] = {}
        upstream_fanned: tuple[str, list[str], str] | None = None
        for sname, meta in source_metas:
            if meta.get("already_fanned_out"):
                upstream_fanned = (
                    meta.get("parent_entity") or "root",
                    meta.get("joined_facts", [sname]),
                    sname,
                )
            elif meta.get("one_to_many_fact"):
                parent = meta.get("parent_entity") or "root"
                origin = meta.get("origin", sname)
                if meta.get("parent_key"):
                    parent_key_by_parent[parent] = str(meta["parent_key"])
                if origin not in unagg_by_parent.setdefault(parent, []):
                    unagg_by_parent[parent].append(origin)
        if _has_row_sensitive_agg(select):
            scope_name = _select_scope_name(select)
            if upstream_fanned is not None:
                fanout_detected = True
                parent_name, joined_facts, upstream_source = upstream_fanned
                pkey = next(
                    (
                        str(entities.get(t, {}).get("parent_key"))
                        for t in joined_facts
                        if entities.get(t, {}).get("parent_key")
                    ),
                    f"{parent_name}_id",
                )
                line_no = _find_line(sql, [*joined_facts, upstream_source], scope_hint=upstream_source)
                add(
                    "join_fanout",
                    "failed",
                    f"检测到 1:N 多事实表连接放大风险（Chasm Trap）：上游 CTE/子查询直接裸连了未按 {parent_name} 主键预聚合的 {joined_facts}，外层聚合会导致 SUM/AVG/COUNT 乘法失真；请先分别按主键预聚合。",
                    severity="hard",
                    location={
                        "scope": upstream_source,
                        "tables": list(joined_facts),
                        "line": line_no,
                        "snippet": _snippet(select, dialect),
                    },
                    suggested_fix=(
                        f"拆分上游 {upstream_source}，将 {', '.join(joined_facts)} 分别在独立 CTE 中按 {pkey} "
                        f"预聚合（GROUP BY {pkey}）后再 JOIN。"
                    ),
                )
            for parent, joined_facts in unagg_by_parent.items():
                if len(joined_facts) >= 2:
                    fanout_detected = True
                    pkey = parent_key_by_parent.get(parent) or f"{parent}_id"
                    line_no = _find_line(sql, joined_facts, scope_hint=scope_name)
                    add(
                        "join_fanout",
                        "failed",
                        f"检测到 1:N 多事实表连接放大风险（Chasm Trap）：同一查询作用域直接连接了未按 {parent} 主键预聚合的 {joined_facts}，会导致 SUM/AVG/COUNT 乘法失真；请先在独立 CTE 中按主键预聚合或改用 EXISTS。",
                        severity="hard",
                        location={
                            "scope": scope_name,
                            "tables": list(joined_facts),
                            "line": line_no,
                            "snippet": _snippet(select, dialect),
                        },
                        suggested_fix=(
                            f"将 {joined_facts[0]} 与 {joined_facts[1]} 分别在独立 CTE 中按 {pkey} 预聚合"
                            f"（如 WITH {joined_facts[0]}_agg AS (SELECT {pkey}, ... FROM {joined_facts[0]} GROUP BY {pkey})）后再 JOIN。"
                        ),
                    )
    if not fanout_detected:
        add("join_fanout", "passed", "所有 SELECT/CTE 作用域均未发现多张未预聚合 1:N 事实表裸连放大", severity="hard")

    # 2. Mandatory Entity Status Filter Check across all scopes (CTE-aware & UNION-branch-aware!)
    requires_valid_orders = (
        (contract is not None and contract.metric in {"gmv", "item_sales", "orders", "buyers", "paid_amount", "aov"})
        or ("有效订单" in question and not any(w in question for w in ("含取消", "全部订单", "取消率")))
    )
    orders_meta = entities.get("orders", {})
    status_col = orders_meta.get("mandatory_status_column")
    required_excluded = set(orders_meta.get("excluded_statuses", []))

    all_referenced_tables = {t.name for t in tree.find_all(exp.Table)} - set(cte_map)
    if requires_valid_orders and status_col and "orders" in all_referenced_tables:
        cte_excluded: dict[str, set[str]] = {}
        cte_touches_orders: set[str] = set()
        for cte in tree.find_all(exp.CTE):
            cname = cte.alias_or_name
            cbody = cte.this
            if not isinstance(cbody, exp.Select):
                continue
            c_tables = {t.name for t in cbody.find_all(exp.Table)}
            if "orders" in c_tables or (c_tables & cte_touches_orders):
                cte_touches_orders.add(cname)
                inherited: set[str] = set()
                for ref in c_tables & cte_touches_orders:
                    if ref != cname:
                        inherited |= cte_excluded.get(ref, set())
                own_exc, _ = _status_excluded_in_atoms(_select_predicates(cbody), status_col)
                cte_excluded[cname] = inherited | own_exc

        # Check top-level query branches (each UNION branch must independently exclude invalid statuses)
        top_branches: list[exp.Select] = []
        stack: list[exp.Expression] = [tree]
        while stack:
            cur = stack.pop()
            if isinstance(cur, exp.Union):
                stack.append(cur.expression)
                stack.append(cur.this)
            elif isinstance(cur, exp.Select):
                top_branches.append(cur)

        branch_results: list[tuple[exp.Select, set[str], bool]] = []
        for branch in top_branches:
            b_tables = {t.name for t in branch.find_all(exp.Table)}
            if "orders" not in b_tables and not (b_tables & cte_touches_orders):
                continue
            b_exc: set[str] = set()
            b_ment = False
            for ref in b_tables & cte_touches_orders:
                b_exc |= cte_excluded.get(ref, set())
                if cte_excluded.get(ref):
                    b_ment = True
            for sel in [branch, *branch.find_all(exp.Select)]:
                exc, ment = _status_excluded_in_atoms(_select_predicates(sel), status_col)
                b_exc |= exc
                b_ment = b_ment or ment
            branch_results.append((branch, b_exc, b_ment))

        if branch_results and all(required_excluded <= b_exc for _, b_exc, _ in branch_results):
            add(
                "mandatory_entity_filter",
                "passed",
                f"已在查询作用域中排除无效状态 {sorted(required_excluded)}",
                severity="soft",
            )
        elif any(not b_ment for _, _, b_ment in branch_results):
            missing_branch = next(b for b, _, b_ment in branch_results if not b_ment)
            b_scope = _select_scope_name(missing_branch)
            excluded_sql = ", ".join(f"'{s}'" for s in sorted(required_excluded))
            line_no = _find_line(sql, ["orders"], scope_hint=b_scope)
            add(
                "mandatory_entity_filter",
                "failed",
                f"当前指标或问题要求有效订单，但存在查询分支未对 orders.{status_col} 排除 {sorted(required_excluded)}",
                severity="soft",
                location={
                    "scope": b_scope,
                    "tables": ["orders"],
                    "line": line_no,
                    "snippet": _snippet(missing_branch, dialect),
                },
                suggested_fix=f"在涉及 orders 的查询分支中补充过滤条件: orders.{status_col} NOT IN ({excluded_sql})",
            )
        else:
            add(
                "mandatory_entity_filter",
                "not_covered",
                f"已包含 {status_col} 条件，但表达式形态未静态证明等价",
                severity="soft",
            )

    # 3. Contract Time Attribution & Child-Grain Collapse Check (when explicit contract is supplied)
    if contract is not None and catalog is not None and contract.metric in catalog.contracts:
        spec = catalog.contracts[contract.metric]
        expected_time = spec.get("time", "").split(".")[-1]
        time_columns = {
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "review_creation_date",
            "order_delivered_carrier_date",
        }
        used_date_cols: set[str] = set()
        first_mismatch_select: exp.Select | None = None
        for select in tree.find_all(exp.Select):
            for atom in _select_predicates(select):
                if isinstance(atom, (exp.GTE, exp.GT, exp.LT, exp.LTE)) and _lit_str(atom.expression):
                    col = _col_name(atom.this)
                    if col in time_columns:
                        used_date_cols.add(col)
                        if expected_time and col != expected_time and first_mismatch_select is None:
                            first_mismatch_select = select
        if expected_time and used_date_cols and expected_time not in used_date_cols:
            scope_name = _select_scope_name(first_mismatch_select) if first_mismatch_select else "main_query"
            line_no = _find_line(sql, sorted(used_date_cols), scope_hint=scope_name)
            add(
                "contract_time_column",
                "failed",
                f"SQL 时间过滤字段 {sorted(used_date_cols)} 与指标 {contract.metric} 归属字段 {expected_time} 冲突",
                severity="hard",
                location={
                    "scope": scope_name,
                    "columns": sorted(used_date_cols),
                    "line": line_no,
                    "snippet": _snippet(first_mismatch_select, dialect) if first_mismatch_select else sql[:140],
                },
                suggested_fix=f"将时间过滤字段 {', '.join(sorted(used_date_cols))} 替换为指标 {contract.metric} 的规范归属字段 {expected_time}",
            )

    # 4. Temporal Safety Guardrails (Meituan-aligned: no volatile system clock, no cross-year month collision, no BETWEEN tail truncation)
    clock_hit: tuple[str, exp.Expression] | None = None
    for node in tree.walk():
        if isinstance(node, (exp.CurrentDate, exp.CurrentTimestamp, exp.CurrentTime)):
            clock_hit = (node.sql(dialect=dialect), node)
            break
        if isinstance(node, exp.Anonymous) and node.name.lower() in _VOLATILE_CLOCK_NAMES:
            clock_hit = (node.name, node)
            break
    if clock_hit is not None:
        clk_name, clk_node = clock_hit
        parent_sel = clk_node.find_ancestor(exp.Select)
        scope_name = _select_scope_name(parent_sel) if parent_sel else "main_query"
        line_no = _find_line(sql, [clk_name], scope_hint=scope_name)
        add(
            "volatile_clock_function",
            "failed",
            f"检测到易变系统时钟函数 {clk_name}：数仓数据窗口可能与宿主机当前年份不同步，直接使用系统时间会导致查错年份或空集。",
            severity="hard",
            location={
                "scope": scope_name,
                "line": line_no,
                "snippet": _snippet(parent_sel, dialect) if parent_sel else sql[:140],
            },
            suggested_fix="移除系统时钟函数，改为基于数仓数据截止日的显式 ISO 日期范围（>= 'YYYY-MM-DD' AND < 'YYYY-MM-DD'），或使用 execute_comparison(time_preset=...)。",
        )

    single_year_bounded = _bounded_to_single_year(tree)
    for select in tree.find_all(exp.Select):
        group = select.args.get("group")
        if not group:
            continue
        resolved_groups = [_resolve_group_expr(select, g) for g in (group.expressions or [])]
        yearless_nodes = [g for g in resolved_groups if _is_yearless_period_expr(g)]
        has_year_group = any(_has_year_dimension_expr(g) for g in resolved_groups)
        if yearless_nodes and not has_year_group and not single_year_bounded:
            scope_name = _select_scope_name(select)
            offending = _snippet(yearless_nodes[0], dialect, max_len=80)
            line_no = _find_line(sql, ["GROUP", offending.split("(")[0]], scope_hint=scope_name)
            add(
                "cross_year_month_collision",
                "failed",
                f"检测到跨年纯周期分组混叠风险：GROUP BY 仅包含不含年份的周期表达式 `{offending}` 且未限定单一自然年，会把去年同月/同周与今年数据混叠求和。",
                severity="hard",
                location={
                    "scope": scope_name,
                    "line": line_no,
                    "snippet": _snippet(select, dialect),
                },
                suggested_fix="改用带年份的分组键（如 strftime(col, '%Y-%m') 或同时按 YEAR 与 MONTH 分组），或在 WHERE 中显式限定单一自然年范围。",
            )
            break

    for between in tree.find_all(exp.Between):
        low_s = _lit_str(between.args.get("low")) or ""
        high_s = _lit_str(between.args.get("high")) or ""
        if (
            _ISO_DATE_ONLY_RE.match(low_s.strip())
            and _ISO_DATE_ONLY_RE.match(high_s.strip())
            and not _is_cast_to_date(between.this)
        ):
            parent_sel = between.find_ancestor(exp.Select)
            scope_name = _select_scope_name(parent_sel) if parent_sel else "main_query"
            line_no = _find_line(sql, ["BETWEEN", high_s], scope_hint=scope_name)
            add(
                "date_between_tail_truncation",
                "failed",
                f"检测到在非 DATE 强转列上使用 `BETWEEN '{low_s}' AND '{high_s}'`：若该列为 TIMESTAMP，将漏掉结束日 {high_s} 当天 00:00:01–23:59:59 的全部数据。",
                severity="soft",
                location={
                    "scope": scope_name,
                    "line": line_no,
                    "snippet": _snippet(between, dialect),
                },
                suggested_fix=f"改用左闭右开区间：col >= '{low_s}' AND col < '<{high_s} 的次日 YYYY-MM-DD>'。",
            )
            break

    add("semantic_coverage", "not_covered", "已完成通用 AST 扇出放大、实体状态、时间归属与跨年时间安全护栏检查；自由 SQL 任意代数等价性不做过度宣称")
    return checks
