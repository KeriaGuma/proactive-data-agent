"""Dynamic warehouse watermark rolling windows, historical Z-Score baselines, and Subspace Spotlight scanner."""
from __future__ import annotations

import math
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from chatbi.contracts import ComparisonPreset, Period, Plan, State
from chatbi.engine.database import Database
from chatbi.guardrails.semantics import Catalog
from chatbi.ontology.model import BusinessOntology, MonitorRule
from chatbi.orchestration.investigation import AnalyzeDimension, InvestigationTools

_WEEKDAY_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def _shift_year_clamped(d: date, years: int) -> date:
    """Shift a calendar date by `years`, clamping Feb 29 -> Feb 28 on non-leap years."""
    target_year = d.year + years
    try:
        return d.replace(year=target_year)
    except ValueError:
        return date(target_year, d.month, 28)


def _format_period_calendar(period: Period) -> dict[str, Any]:
    """Deterministically annotate inclusive date bounds, span days, and weekdays (never LLM-computed)."""
    s = date.fromisoformat(period.start)
    e_excl = date.fromisoformat(period.end)
    e_incl = e_excl - timedelta(days=1)
    return {
        "start": period.start,
        "end_exclusive": period.end,
        "end_inclusive": str(e_incl),
        "days": (e_excl - s).days,
        "start_weekday": _WEEKDAY_ZH[s.weekday()],
        "end_weekday": _WEEKDAY_ZH[e_incl.weekday()],
    }


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    ny, nm = divmod(year * 12 + month, 12)
    end = date(ny, nm + 1, 1)
    return start, end


def _prev_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def resolve_comparison_preset(
    db: Database,
    catalog: Catalog,
    preset: ComparisonPreset,
    *,
    min_observed_days: int = 25,
) -> tuple[Period, Period, dict[str, Any]]:
    """Deterministically resolve semantic comparison presets from live warehouse watermark (zero LLM date math)."""
    wm: date | None = None
    try:
        wm = query_warehouse_watermark(db)
    except Exception:
        wm = None
    fallback_wm = catalog.spec.end - timedelta(days=1)
    anchor = wm if (wm is not None and catalog.spec.start <= wm <= fallback_wm) else fallback_wm

    if preset == "yoy_ytd":
        a_start = date(anchor.year, 1, 1)
        a_end = anchor + timedelta(days=1)
        b_start = date(anchor.year - 1, 1, 1)
        b_end = _shift_year_clamped(anchor, -1) + timedelta(days=1)
    elif preset == "rolling_7d_wow":
        a_end = anchor + timedelta(days=1)
        a_start = a_end - timedelta(days=7)
        b_end = a_start
        b_start = b_end - timedelta(days=7)
    elif preset == "mtd_vs_prev":
        a_start = date(anchor.year, anchor.month, 1)
        a_end = anchor + timedelta(days=1)
        span_days = (a_end - a_start).days
        py, pm = _prev_month(anchor.year, anchor.month)
        b_start, prev_full_end = _month_bounds(py, pm)
        b_end = min(prev_full_end, b_start + timedelta(days=span_days))
    elif preset in {"rolling_mom", "yoy_last_month"}:
        y, m = anchor.year, anchor.month
        a_start, a_end = _month_bounds(y, m)
        try:
            obs_sql = (
                "SELECT COUNT(DISTINCT CAST(o.order_purchase_timestamp AS DATE)) AS d "
                "FROM orders o WHERE o.order_status NOT IN ('canceled', 'unavailable') "
                "AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.order_id) "
                f"AND o.order_purchase_timestamp >= TIMESTAMP '{a_start}' "
                f"AND o.order_purchase_timestamp < TIMESTAMP '{a_end}'"
            )
            obs_days = int(db.execute(obs_sql).rows[0][0] or 0)
            if obs_days < min_observed_days:
                py, pm = _prev_month(y, m)
                cand_start, cand_end = _month_bounds(py, pm)
                cand_obs = int(
                    db.execute(
                        obs_sql.replace(str(a_start), str(cand_start)).replace(str(a_end), str(cand_end))
                    ).rows[0][0]
                    or 0
                )
                if cand_obs >= min_observed_days:
                    y, m = py, pm
                    a_start, a_end = cand_start, cand_end
        except Exception:
            pass
        if preset == "yoy_last_month":
            b_start, b_end = _month_bounds(y - 1, m)
        else:
            by, bm = _prev_month(y, m)
            b_start, b_end = _month_bounds(by, bm)
    else:
        raise ValueError(f"comparison_plan: 不支持的相对周期预设 {preset!r}")

    before = Period(start=str(b_start), end=str(b_end))
    after = Period(start=str(a_start), end=str(a_end))
    meta = {
        "preset": preset,
        "watermark_date": str(anchor),
        "watermark_source": "warehouse_live" if wm is not None else "catalog_cutoff",
        "before_calendar": _format_period_calendar(before),
        "after_calendar": _format_period_calendar(after),
    }
    return before, after, meta


def query_warehouse_watermark(db: Database) -> date | None:
    """Detect the latest valid order date visible under the caller's RLS scope."""
    sql = (
        "SELECT MAX(CAST(o.order_purchase_timestamp AS DATE)) AS max_dt "
        "FROM orders o "
        "WHERE o.order_status NOT IN ('canceled', 'unavailable') "
        "AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.order_id)"
    )
    tbl = db.execute(sql)
    if not tbl.rows or tbl.rows[0][0] is None:
        return None
    raw = tbl.rows[0][0]
    return raw if isinstance(raw, date) else date.fromisoformat(str(raw)[:10])


def resolve_monitor_periods(db: Database, rule: MonitorRule) -> tuple[Period, Period, dict[str, Any]]:
    """Resolve static or dynamic watermark-anchored `(before, after)` periods."""
    if rule.window_policy == "static":
        assert rule.before is not None and rule.after is not None
        return rule.before, rule.after, {"window_policy": "static", "watermark_date": None}

    wm = query_warehouse_watermark(db)
    if wm is None:
        if rule.before and rule.after:
            return rule.before, rule.after, {"window_policy": rule.window_policy, "watermark_date": None}
        return Period(start="2018-07-01", end="2018-08-01"), Period(start="2018-08-01", end="2018-09-01"), {
            "window_policy": rule.window_policy,
            "watermark_date": None,
        }

    if rule.window_policy == "rolling_7d_wow":
        after_end = wm + timedelta(days=1)
        after_start = after_end - timedelta(days=7)
        before_end = after_start
        before_start = before_end - timedelta(days=7)
        return (
            Period(start=str(before_start), end=str(before_end)),
            Period(start=str(after_start), end=str(after_end)),
            {"window_policy": "rolling_7d_wow", "watermark_date": str(wm)},
        )

    if rule.window_policy == "mtd_vs_prev":
        cur_start = date(wm.year, wm.month, 1)
        cur_end = wm + timedelta(days=1)
        span_days = (cur_end - cur_start).days
        py, pm = _prev_month(wm.year, wm.month)
        prev_start, prev_full_end = _month_bounds(py, pm)
        prev_end = min(prev_full_end, prev_start + timedelta(days=span_days))
        return (
            Period(start=str(prev_start), end=str(prev_end)),
            Period(start=str(cur_start), end=str(cur_end)),
            {"window_policy": "mtd_vs_prev", "watermark_date": str(wm)},
        )

    # rolling_mom: anchor on watermark's calendar month if it has >= min_observed_days, else step back 1 month
    y, m = wm.year, wm.month
    a_start, a_end = _month_bounds(y, m)
    obs_sql = (
        "SELECT COUNT(DISTINCT CAST(o.order_purchase_timestamp AS DATE)) AS d "
        "FROM orders o WHERE o.order_status NOT IN ('canceled', 'unavailable') "
        "AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id = o.order_id) "
        f"AND o.order_purchase_timestamp >= TIMESTAMP '{a_start}' "
        f"AND o.order_purchase_timestamp < TIMESTAMP '{a_end}'"
    )
    obs_days = int(db.execute(obs_sql).rows[0][0] or 0)
    if obs_days < rule.min_observed_days:
        py, pm = _prev_month(y, m)
        cand_start, cand_end = _month_bounds(py, pm)
        cand_obs = int(
            db.execute(
                obs_sql.replace(str(a_start), str(cand_start)).replace(str(a_end), str(cand_end))
            ).rows[0][0]
            or 0
        )
        if cand_obs >= rule.min_observed_days:
            y, m = py, pm
            a_start, a_end = cand_start, cand_end

    by, bm = _prev_month(y, m)
    b_start, b_end = _month_bounds(by, bm)
    return (
        Period(start=str(b_start), end=str(b_end)),
        Period(start=str(a_start), end=str(a_end)),
        {"window_policy": "rolling_mom", "watermark_date": str(wm)},
    )


def compute_historical_zscore(
    db: Database,
    catalog: Catalog,
    *,
    metric: str,
    after: Period,
    after_val: float,
    filters: dict[str, str] | None = None,
    lookback: int = 6,
) -> dict[str, Any] | None:
    """Compute historical mean, std, and Z-Score across preceding equal-span periods within certified window."""
    if metric not in catalog.contracts:
        return None
    a_start = date.fromisoformat(after.start)
    a_end = date.fromisoformat(after.end)
    span = a_end - a_start
    if span.days <= 0:
        return None

    is_monthly = a_start.day == 1 and a_end.day == 1 and 27 <= span.days <= 32
    history_vals: list[float] = []
    cur_y, cur_m = a_start.year, a_start.month
    cur_end = a_start

    for _ in range(lookback):
        if is_monthly:
            cur_y, cur_m = _prev_month(cur_y, cur_m)
            p_start, p_end = _month_bounds(cur_y, cur_m)
        else:
            p_end = cur_end
            p_start = p_end - span
            cur_end = p_start
        if p_start < catalog.spec.start:
            break
        try:
            plan = Plan(metric=metric, start=str(p_start), end=str(p_end), filters=filters or {})
            sql, _ = catalog.compile(plan)
            tbl = db.execute(sql)
            val = tbl.rows[0][0] if tbl.rows else None
            if val is not None and float(val) > 0:
                history_vals.append(float(val))
        except Exception:
            continue

    if len(history_vals) < 3:
        return None

    mean = sum(history_vals) / len(history_vals)
    variance = sum((v - mean) ** 2 for v in history_vals) / len(history_vals)
    std = math.sqrt(variance)
    z_score = (after_val - mean) / std if std > 1e-6 else 0.0
    return {
        "lookback_periods": len(history_vals),
        "historical_mean": round(mean, 2),
        "historical_std": round(std, 2),
        "z_score": round(z_score, 2),
        "confidence_band_2sigma": [round(max(0.0, mean - 2 * std), 2), round(mean + 2 * std, 2)],
    }


def scan_subspace_spotlight(
    inv_tools: InvestigationTools,
    state: State,
    inv: Any,
    rule: MonitorRule,
    *,
    before_total: Decimal,
    unit: str,
    scope_dimension: str | None,
    scope_values: list[str],
    ontology: BusinessOntology,
) -> dict[str, Any] | None:
    """Scan 1st-order slices when headline total appears calm to uncover masked regional/category crashes."""
    if before_total <= 0:
        return None
    drilldown_order = ontology.get_drilldown_path(rule.metric)
    available_dims = set(inv_tools.dimensions())
    candidate_dims = [
        d
        for d in drilldown_order
        if d in available_dims and not (d == scope_dimension and len(scope_values) == 1)
    ]

    best_anomaly: dict[str, Any] | None = None
    for dim in candidate_dims[:2]:
        dim_res = inv_tools.analyze_dimension(state, inv, AnalyzeDimension(dimension=dim))
        for r in dim_res["preview"]:
            key, b_raw, a_raw, d_raw, g_raw = r[0], r[1], r[2], r[3], r[4]
            if b_raw is None or d_raw is None or g_raw is None:
                continue
            b_dec = Decimal(str(b_raw))
            d_dec = Decimal(str(d_raw))
            g_f = float(g_raw)
            share = float(b_dec / before_total) if before_total > 0 else 0.0
            if share < rule.subspace_min_share:
                continue
            slice_dir = "drop" if d_dec < 0 else "spike"
            if rule.direction != "both" and rule.direction != slice_dir:
                continue
            if abs(g_f) < rule.subspace_min_pct_change:
                continue
            if abs(float(d_dec)) < max(500.0, rule.min_abs_delta * 0.20):
                continue

            # Found a high-weight masked subspace anomaly! Also check offsetting slice for narrative clarity.
            offsets = [
                {"key": str(orow[0]), "delta": float(Decimal(str(orow[3]))), "pct_change": float(orow[4] or 0)}
                for orow in dim_res["preview"]
                if orow[3] is not None
                and ((slice_dir == "drop" and Decimal(str(orow[3])) > 0) or (slice_dir == "spike" and Decimal(str(orow[3])) < 0))
            ]
            offsets.sort(key=lambda x: abs(x["delta"]), reverse=True)

            # Drill 1 orthogonal level into this anomalous slice
            second_order: list[dict[str, Any]] = []
            ortho = ontology.get_orthogonal_dimension(rule.metric, dim)
            if ortho and ortho in available_dims and ortho != dim:
                try:
                    sub_res = inv_tools.analyze_dimension(
                        state,
                        inv,
                        AnalyzeDimension(dimension=ortho, parent_artifact=dim_res["artifact"], focus_key=str(key)),
                    )
                    for sr in sub_res["preview"][:3]:
                        if sr[3] is not None:
                            second_order.append(
                                {
                                    "parent_filter": f"{dim}={key}",
                                    "dimension": ortho,
                                    "key": str(sr[0]),
                                    "delta": f"{float(Decimal(str(sr[3]))):,.2f} {unit}",
                                    "contribution_pct": f"{float(sr[5] or 0) * 100:+.2f}%",
                                    "artifact": sub_res["artifact"],
                                }
                            )
                except Exception:
                    pass

            cand = {
                "dimension": dim,
                "key": str(key),
                "direction": slice_dir,
                "before_value": float(b_dec),
                "after_value": float(Decimal(str(a_raw or 0))),
                "delta_raw": float(d_dec),
                "delta_display": f"{float(d_dec):,.2f} {unit}",
                "pct_change": round(g_f, 4),
                "pct_change_display": f"{g_f * 100:+.2f}%",
                "baseline_share_pct": round(share * 100, 2),
                "offsetting_slices": offsets[:2],
                "second_order_drivers": second_order,
                "artifact": dim_res["artifact"],
            }
            if best_anomaly is None or abs(cand["delta_raw"]) > abs(best_anomaly["delta_raw"]):
                best_anomaly = cand

    return best_anomaly
