"""Read-only analytical warehouse adapter with AST-level Row-Level Security (RLS) injection."""
from __future__ import annotations

import hashlib
import threading
from contextlib import contextmanager
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp

from chatbi.contracts import Table, TenantScope


class SQLRejected(ValueError):
    pass


ALLOWED_CUSTOM_FUNCTIONS = {
    "strftime", "date_trunc", "to_char", "date_part", "round", "abs", "ceil", "floor",
    "greatest", "least", "regexp_replace", "regexp_matches", "string_agg", "percentile_cont",
}


def readonly_sql(sql: str, tables: set[str], dialect: str = "duckdb") -> str:
    statements = sqlglot.parse(sql, read=dialect)
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise SQLRejected("只允许单条只读 SELECT 查询")
    tree = statements[0]
    forbidden = (
        exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop,
        exp.Command, exp.Copy, exp.Into, exp.Transaction, exp.Merge,
    )
    if any(isinstance(node, forbidden) for node in tree.walk()):
        raise SQLRejected("查询包含被禁止的写入或管理语句")
    known_lower = {t.lower() for t in tables}
    ctes = {node.alias_or_name.lower() for node in tree.find_all(exp.CTE)}
    if any(name.startswith("__rls_") for name in ctes):
        raise SQLRejected("不允许使用系统保留前缀 __rls_ 定义 CTE")
    shadowed = ctes & known_lower
    if shadowed:
        raise SQLRejected(f"禁止定义与物理表同名的 CTE 遮蔽表引用: {sorted(shadowed)}")
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.catalog or table.db:
            raise SQLRejected("不允许外部表函数、跨库访问或系统目录引用")
        if table.name.lower() not in known_lower | ctes:
            raise SQLRejected(f"未知或未授权的表: {table.name}")
    for fn in tree.find_all(exp.Anonymous):
        if fn.name.lower() not in ALLOWED_CUSTOM_FUNCTIONS:
            raise SQLRejected(f"不支持的自定义或管理函数: {fn.name}")
    return sql


def inject_tenant_rls(
    sql: str,
    scope: TenantScope | None,
    rls_policies: dict[str, dict[str, str]],
    dialect: str = "duckdb",
) -> str:
    """Rewrite base table accesses into tenant-filtered CTE views without duplicating physical DB files."""
    if scope is None or scope.unrestricted:
        return sql
    if not scope.allowed_values:
        raise SQLRejected("当前租户权限范围为空，拒绝查询")
    dim_policy_raw = rls_policies.get(scope.dimension or "")
    if not dim_policy_raw:
        raise SQLRejected(f"未定义维度 {scope.dimension!r} 的行级安全策略")
    dim_policy = {k.lower(): v for k, v in dim_policy_raw.items()}

    tree = sqlglot.parse_one(sql, read=dialect)
    user_ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    if any(name.startswith("__rls_") for name in user_ctes):
        raise SQLRejected("rls_guard: 禁止使用系统保留前缀 __rls_")
    shadowed = user_ctes & set(dim_policy)
    if shadowed:
        raise SQLRejected(f"rls_guard: 禁止定义与受保护物理表同名的 CTE 遮蔽行级隔离: {sorted(shadowed)}")

    referenced_protected: list[str] = []
    for tbl in tree.find_all(exp.Table):
        tname = tbl.name.lower()
        if tname in dim_policy and tname not in user_ctes and tname not in referenced_protected:
            referenced_protected.append(tname)
    if not referenced_protected:
        return sql

    safe_literals = ", ".join(exp.Literal.string(v).sql(dialect=dialect) for v in sorted(set(scope.allowed_values)))
    rls_alias_map = {name: f"__rls_{name}" for name in referenced_protected}

    def rewrite_table(node: exp.Expression) -> exp.Expression:
        if (
            isinstance(node, exp.Table)
            and node.name.lower() in rls_alias_map
            and node.name.lower() not in user_ctes
            and not node.db
        ):
            tname = node.name.lower()
            alias = node.args.get("alias") or exp.TableAlias(this=exp.to_identifier(node.name))
            return exp.Table(this=exp.to_identifier(rls_alias_map[tname]), alias=alias)
        return node

    rewritten = tree.transform(rewrite_table)
    rls_ctes: list[exp.CTE] = []
    for table_name in referenced_protected:
        template = dim_policy[table_name].format(values=safe_literals)
        subquery = sqlglot.parse_one(template, read=dialect)
        rls_ctes.append(exp.CTE(this=subquery, alias=exp.TableAlias(this=exp.to_identifier(rls_alias_map[table_name]))))

    existing_with = rewritten.args.get("with_")
    if existing_with:
        existing_with.set("expressions", rls_ctes + list(existing_with.expressions))
    else:
        rewritten.set("with_", exp.With(expressions=rls_ctes))
    return rewritten.sql(dialect=dialect)


def enforce_column_rbac(
    sql: str,
    scope: TenantScope | None,
    restricted_columns: dict[str, list[str]] | None,
    dialect: str = "duckdb",
) -> str:
    """Block sensitive PII/free-text columns, whole-row struct projections, COLUMNS(), and SELECT * on restricted tables."""
    if scope is None or scope.unrestricted or not restricted_columns:
        return sql
    tree = sqlglot.parse_one(sql, read=dialect)
    restricted_all = {col.lower() for cols in restricted_columns.values() for col in cols}
    protected_tables = {t.lower() for t in restricted_columns}

    if list(tree.find_all(exp.Columns)):
        raise SQLRejected("column_rbac: 受限角色禁止使用动态 COLUMNS() 通配表达式")

    for select in tree.find_all(exp.Select):
        direct_tables: set[str] = set()
        protected_bindings: set[str] = set()
        from_clause = select.args.get("from_") or select.args.get("from")
        if from_clause and isinstance(from_clause.this, exp.Table):
            tbl = from_clause.this
            tname = tbl.name.lower()
            direct_tables.add(tname)
            if tname in protected_tables:
                protected_bindings.add((tbl.alias or tbl.name).lower())
        for join in select.args.get("joins") or []:
            if isinstance(join.this, exp.Table):
                tbl = join.this
                tname = tbl.name.lower()
                direct_tables.add(tname)
                if tname in protected_tables:
                    protected_bindings.add((tbl.alias or tbl.name).lower())
            for ident in join.args.get("using") or []:
                uname = ident.name.lower() if hasattr(ident, "name") else str(ident).lower()
                if uname in restricted_all:
                    raise SQLRejected(f"column_rbac: 当前角色无权在 USING 子句访问敏感列 {uname}")

        # Block whole-row struct references (e.g., DuckDB `SELECT c FROM customers c` or `CAST(c AS VARCHAR)`)
        if protected_bindings:
            for col in select.find_all(exp.Column):
                if col.find_ancestor(exp.Select) is not select:
                    continue
                if not col.table and col.name.lower() in protected_bindings:
                    raise SQLRejected(
                        f"column_rbac: 受限角色禁止将含敏感字段的表别名 {col.name!r} 作为整行结构体读取，请显式列出授权字段"
                    )

    for star in tree.find_all(exp.Star):
        if isinstance(star.parent, exp.Count):
            continue
        parent_select = star.find_ancestor(exp.Select)
        if not parent_select:
            continue
        direct_tables = set()
        from_clause = parent_select.args.get("from_") or parent_select.args.get("from")
        if from_clause and isinstance(from_clause.this, exp.Table):
            direct_tables.add(from_clause.this.name.lower())
        for join in parent_select.args.get("joins") or []:
            if isinstance(join.this, exp.Table):
                direct_tables.add(join.this.name.lower())
        if direct_tables & protected_tables:
            raise SQLRejected("column_rbac: 受限角色禁止对含敏感字段的表执行 SELECT *，请显式列出授权字段")

    for col in tree.find_all(exp.Column):
        if col.name.lower() in restricted_all:
            raise SQLRejected(f"column_rbac: 当前角色无权访问敏感列 {col.name}")
    return sql


def _select_is_scalar_or_grouped_agg(select: exp.Select) -> bool:
    if select.args.get("group") is not None:
        return True
    for proj in select.selects:
        for agg in proj.find_all(exp.AggFunc):
            if agg.find_ancestor(exp.Select) is select and agg.find_ancestor(exp.Window) is None:
                return True
    return False


def enforce_detail_limit(sql: str, detail_limit: int | None = 1000, dialect: str = "duckdb") -> str:
    """Automatically append LIMIT to unaggregated detail queries to prevent accidental full-table dumps."""
    if not detail_limit or detail_limit <= 0:
        return sql
    tree = sqlglot.parse_one(sql, read=dialect)
    if tree.args.get("limit") is not None:
        return sql
    if isinstance(tree, exp.Select):
        if _select_is_scalar_or_grouped_agg(tree):
            return sql
        return tree.limit(detail_limit).sql(dialect=dialect)
    if isinstance(tree, exp.Union):
        top_branches: list[exp.Select] = []
        stack: list[exp.Expression] = [tree]
        while stack:
            cur = stack.pop()
            if isinstance(cur, exp.Union):
                stack.append(cur.expression)
                stack.append(cur.this)
            elif isinstance(cur, exp.Select):
                top_branches.append(cur)
        if top_branches and all(_select_is_scalar_or_grouped_agg(b) for b in top_branches):
            return sql
        return tree.limit(detail_limit).sql(dialect=dialect)
    return sql


class Database:
    """Read-only DuckDB / PostgreSQL execution engine with timeout interruption, AST RLS, and column RBAC."""

    _schema_cache: dict[str, list[dict]] = {}
    _profile_cache: dict[tuple, dict[str, dict[str, list[str]]]] = {}
    _schema_lock = threading.Lock()

    def __init__(
        self,
        location: str,
        timeout: float = 15.0,
        max_rows: int = 100_000,
        tenant_scope: TenantScope | None = None,
        rls_policies: dict[str, dict[str, str]] | None = None,
        restricted_columns: dict[str, list[str]] | None = None,
        detail_limit: int | None = 1000,
    ):
        self.location = location
        self.timeout = timeout
        self.max_rows = max_rows
        self.tenant_scope = tenant_scope or TenantScope()
        self.rls_policies = rls_policies or {}
        self.restricted_columns = restricted_columns or {}
        self.detail_limit = detail_limit
        self.postgres = location.startswith(("postgresql://", "postgres://"))
        self.dialect = "postgres" if self.postgres else "duckdb"

    def with_scope(
        self,
        scope: TenantScope,
        rls_policies: dict[str, dict[str, str]] | None = None,
        restricted_columns: dict[str, list[str]] | None = None,
    ) -> Database:
        return Database(
            self.location,
            timeout=self.timeout,
            max_rows=self.max_rows,
            tenant_scope=scope,
            rls_policies=rls_policies if rls_policies is not None else self.rls_policies,
            restricted_columns=restricted_columns if restricted_columns is not None else self.restricted_columns,
            detail_limit=self.detail_limit,
        )

    def identity(self) -> str | None:
        if self.postgres or self.location == ":memory:":
            return None
        p = Path(self.location).resolve()
        stat = p.stat()
        return hashlib.sha256(f"{p}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()

    @contextmanager
    def connect(self):
        c = self._connect()
        try:
            yield c
        finally:
            c.close()

    def _connect(self):
        if self.postgres:
            import psycopg2
            c = psycopg2.connect(self.location, connect_timeout=5)
            c.autocommit = True
            with c.cursor() as cur:
                cur.execute("SELECT rolsuper,rolcreaterole,rolcreatedb FROM pg_roles WHERE rolname=current_user")
                if any(cur.fetchone()):
                    c.close()
                    raise SQLRejected("产品查询必须使用非管理只读角色")
                cur.execute("SET default_transaction_read_only = on")
                cur.execute("SELECT set_config('statement_timeout', %s, false)", (str(int(self.timeout * 1000)),))
            return c
        return duckdb.connect(
            self.location,
            read_only=True,
            config={
                "enable_external_access": "false",
                "autoinstall_known_extensions": "false",
                "autoload_known_extensions": "false",
                "threads": "2",
                "memory_limit": "512MB",
            },
        )

    def schema(self) -> list[dict]:
        ident = self.identity()
        if ident is not None:
            with self._schema_lock:
                cached = self._schema_cache.get(ident)
                if cached is not None:
                    return list(cached)
        with self.connect() as c:
            cursor = c.cursor() if self.postgres else c
            cursor.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema IN ('public', 'main') ORDER BY table_name, ordinal_position"
            )
            rows = cursor.fetchall()
        cols = [{"table": r[0], "column": r[1], "type": r[2]} for r in rows]
        if ident is not None:
            with self._schema_lock:
                if len(self._schema_cache) > 64:
                    self._schema_cache.clear()
                self._schema_cache[ident] = cols
        return list(cols)

    def profile_schema(
        self,
        *,
        max_enum_values: int = 8,
        max_enum_cardinality: int = 80,
    ) -> dict[str, dict[str, list[str]]]:
        """Return cached, tenant-scoped, PII-safe low-cardinality enum value samples per table.column."""
        scope = self.tenant_scope
        cache_key = (
            self.identity() or self.location,
            scope.principal,
            scope.dimension,
            tuple(sorted(scope.allowed_values)),
        )
        with self._schema_lock:
            cached = self._profile_cache.get(cache_key)
            if cached is not None:
                return {t: dict(cols) for t, cols in cached.items()}

        restricted_map: dict[str, set[str]] = {}
        if not scope.unrestricted:
            for tbl, cols in (self.restricted_columns or {}).items():
                restricted_map[tbl.lower()] = {c.lower() for c in cols}

        profiles: dict[str, dict[str, list[str]]] = {}
        for col_meta in self.schema():
            tbl = col_meta["table"]
            col = col_meta["column"]
            dtype = str(col_meta.get("type", "")).upper()
            # Only profile string/text categorical columns; skip IDs and restricted PII columns
            if not any(tok in dtype for tok in ("CHAR", "TEXT", "STR", "VARCHAR")):
                continue
            low_col = col.lower()
            if low_col.endswith("_id") or low_col == "id" or "zip" in low_col or "message" in low_col or "comment" in low_col:
                continue
            if low_col in restricted_map.get(tbl.lower(), set()):
                continue
            try:
                sql = (
                    f'SELECT DISTINCT "{col}" AS v FROM "{tbl}" '
                    f'WHERE "{col}" IS NOT NULL ORDER BY 1 LIMIT {max_enum_cardinality + 1}'
                )
                res = self.execute(sql)
                vals = [str(r[0]) for r in res.rows if r and r[0] is not None]
                if not vals or len(vals) > max_enum_cardinality:
                    continue
                if any(len(v) > 48 for v in vals[:max_enum_values]):
                    continue
                profiles.setdefault(tbl, {})[col] = vals[:max_enum_values]
            except Exception:
                continue

        with self._schema_lock:
            if len(self._profile_cache) > 64:
                self._profile_cache.clear()
            self._profile_cache[cache_key] = profiles
        return {t: dict(cols) for t, cols in profiles.items()}

    def prepare_sql(self, sql: str) -> tuple[str, str]:
        """Validate read-only safety, enforce Column RBAC, bound detail LIMIT, and rewrite AST tenant RLS."""
        known = {r["table"] for r in self.schema()}
        # Semantic compiler emits DuckDB dialect SQL; allow either DuckDB or native Postgres on Postgres backends
        parse_dialect = self.dialect
        if self.postgres:
            try:
                readonly_sql(sql, known, "postgres")
            except Exception:
                readonly_sql(sql, known, "duckdb")
                parse_dialect = "duckdb"
        else:
            readonly_sql(sql, known, "duckdb")
        enforce_column_rbac(sql, self.tenant_scope, self.restricted_columns, parse_dialect)
        bounded_sql = enforce_detail_limit(sql, self.detail_limit, parse_dialect)
        effective_sql = inject_tenant_rls(bounded_sql, self.tenant_scope, self.rls_policies, parse_dialect)
        return effective_sql, parse_dialect

    def execute(self, sql: str) -> Table:
        effective_sql, parse_dialect = self.prepare_sql(sql)
        with self.connect() as c:
            timer = None if self.postgres else threading.Timer(self.timeout, c.interrupt)
            if timer:
                timer.start()
            try:
                cursor = c.cursor() if self.postgres else c
                if self.postgres and parse_dialect != "postgres":
                    effective_sql = sqlglot.transpile(effective_sql, read=parse_dialect, write="postgres")[0]
                cursor.execute(effective_sql)
                rows = cursor.fetchmany(self.max_rows + 1)
                if len(rows) > self.max_rows:
                    raise SQLRejected("结果超过行数上限，请缩小查询范围；拒绝返回静默截断结果")
                cols = [d[0] for d in cursor.description]
                if len(cols) != len(set(cols)):
                    raise SQLRejected("输出列名必须唯一")
                return Table(columns=cols, types=[str(d[1]) for d in cursor.description], rows=[list(r) for r in rows])
            finally:
                if timer:
                    timer.cancel()
                    timer.join()


FILES = {
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
}


def import_olist(raw_dir: Path, output: Path) -> dict:
    from chatbi.engine.storage import sha256
    if output.exists():
        raise FileExistsError(f"数据库已存在，导入不会覆盖: {output}")
    missing = [name for name in FILES.values() if not (raw_dir / name).is_file()]
    if missing:
        raise ValueError("缺少 CSV: " + ", ".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"engine": "duckdb", "engine_version": duckdb.__version__, "files": {}, "rows": {}}
    try:
        with duckdb.connect(str(output)) as c:
            for table, name in FILES.items():
                path = raw_dir / name
                zip_col = {
                    "customers": "customer_zip_code_prefix",
                    "sellers": "seller_zip_code_prefix",
                    "geolocation": "geolocation_zip_code_prefix",
                }.get(table)
                options = f", types={{{zip_col!r}: 'VARCHAR'}}" if zip_col else ""
                c.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv(?, header=true, sample_size=-1{options})", [str(path)])
                manifest["files"][name] = sha256(path)
                manifest["rows"][table] = c.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for column in ("price", "freight_value"):
                c.execute(f"ALTER TABLE order_items ALTER {column} TYPE DECIMAL(18,2)")
            c.execute("ALTER TABLE order_payments ALTER payment_value TYPE DECIMAL(18,2)")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return manifest
