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
    ctes = {node.alias_or_name for node in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.catalog or table.db:
            raise SQLRejected("不允许外部表函数、跨库访问或系统目录引用")
        if table.name not in tables | ctes:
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
    dim_policy = rls_policies.get(scope.dimension or "")
    if not dim_policy:
        raise SQLRejected(f"未定义维度 {scope.dimension!r} 的行级安全策略")

    tree = sqlglot.parse_one(sql, read=dialect)
    user_ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    referenced_protected: list[str] = []
    for tbl in tree.find_all(exp.Table):
        if tbl.name in dim_policy and tbl.name not in user_ctes and tbl.name not in referenced_protected:
            referenced_protected.append(tbl.name)
    if not referenced_protected:
        return sql

    safe_literals = ", ".join(exp.Literal.string(v).sql(dialect=dialect) for v in sorted(set(scope.allowed_values)))
    rls_alias_map = {name: f"__rls_{name}" for name in referenced_protected}

    def rewrite_table(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Table) and node.name in rls_alias_map and node.name not in user_ctes and not node.db:
            alias = node.args.get("alias") or exp.TableAlias(this=exp.to_identifier(node.name))
            return exp.Table(this=exp.to_identifier(rls_alias_map[node.name]), alias=alias)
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
    """Block sensitive PII/free-text columns and SELECT * on restricted tables for non-global tenants."""
    if scope is None or scope.unrestricted or not restricted_columns:
        return sql
    tree = sqlglot.parse_one(sql, read=dialect)
    restricted_all = {col.lower() for cols in restricted_columns.values() for col in cols}
    referenced_tables = {t.name.lower() for t in tree.find_all(exp.Table)}
    protected_tables = {t.lower() for t in restricted_columns}
    if referenced_tables & protected_tables:
        for star in tree.find_all(exp.Star):
            parent_select = star.find_ancestor(exp.Select)
            if parent_select and not isinstance(star.parent, exp.Count):
                raise SQLRejected("column_rbac: 受限角色禁止对含敏感字段的表执行 SELECT *，请显式列出授权字段")
    for col in tree.find_all(exp.Column):
        if col.name.lower() in restricted_all:
            raise SQLRejected(f"column_rbac: 当前角色无权访问敏感列 {col.name}")
    return sql


def enforce_detail_limit(sql: str, detail_limit: int | None = 1000, dialect: str = "duckdb") -> str:
    """Automatically append LIMIT to unaggregated detail queries to prevent accidental full-table dumps."""
    if not detail_limit or detail_limit <= 0:
        return sql
    tree = sqlglot.parse_one(sql, read=dialect)
    if not isinstance(tree, exp.Select):
        return sql
    if tree.args.get("limit") is not None or tree.args.get("group") is not None:
        return sql
    has_outer_agg = any(
        list(proj.find_all(exp.AggFunc))
        for proj in tree.selects
    )
    if has_outer_agg:
        return sql
    return tree.limit(detail_limit).sql(dialect=dialect)


class Database:
    """Read-only DuckDB / PostgreSQL execution engine with timeout interruption, AST RLS, and column RBAC."""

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
        if self.postgres:
            return None
        p = Path(self.location).resolve()
        stat = p.stat()
        return hashlib.sha256(f"{p.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()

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
        with self.connect() as c:
            cursor = c.cursor() if self.postgres else c
            cursor.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema IN ('public', 'main') ORDER BY table_name, ordinal_position"
            )
            rows = cursor.fetchall()
        return [{"table": r[0], "column": r[1], "type": r[2]} for r in rows]

    def execute(self, sql: str) -> Table:
        known = {r["table"] for r in self.schema()}
        readonly_sql(sql, known, self.dialect)
        enforce_column_rbac(sql, self.tenant_scope, self.restricted_columns, self.dialect)
        bounded_sql = enforce_detail_limit(sql, self.detail_limit, self.dialect)
        effective_sql = inject_tenant_rls(bounded_sql, self.tenant_scope, self.rls_policies, self.dialect)
        with self.connect() as c:
            timer = None if self.postgres else threading.Timer(self.timeout, c.interrupt)
            if timer:
                timer.start()
            try:
                cursor = c.cursor() if self.postgres else c
                if self.postgres:
                    effective_sql = sqlglot.transpile(effective_sql, read="duckdb", write="postgres")[0]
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
