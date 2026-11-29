"""Multiplicity-preserving bipartite table comparator with Decimal relative/absolute tolerance."""
from __future__ import annotations

import itertools
from decimal import Decimal, InvalidOperation

from chatbi.contracts import Table


def value_equal(actual, expected, atol: Decimal = Decimal("0.000001"), rtol: Decimal = Decimal("0.000001")) -> bool:
    if expected is None or actual is None:
        return actual is None and expected is None
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float, Decimal)) and not isinstance(actual, bool):
        try:
            a, b = Decimal(str(actual)), Decimal(str(expected))
            return a.is_finite() and b.is_finite() and abs(a - b) <= max(atol, rtol * abs(b))
        except (InvalidOperation, ValueError):
            return False
    if hasattr(expected, "isoformat"):
        expected = expected.isoformat()
    if hasattr(actual, "isoformat"):
        actual = actual.isoformat()
    return type(actual) is type(expected) and actual == expected


def rows_equal(rows: list[list], expected_rows: list[list], ordered: bool) -> bool:
    def equal(a, b) -> bool:
        return len(a) == len(b) and all(value_equal(x, y) for x, y in zip(a, b))

    if ordered:
        return all(equal(a, b) for a, b in zip(rows, expected_rows))
    adjacency = [[j for j, e in enumerate(expected_rows) if equal(a, e)] for a in rows]
    matched: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in adjacency[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or augment(matched[j], seen):
                matched[j] = i
                return True
        return False

    return all(augment(i, set()) for i in range(len(rows)))


def compare(actual: Table, expected: Table, ordered: bool = False, column_mode: str = "names") -> dict:
    if not actual.complete or not expected.complete:
        return {"passed": False, "reason": "incomplete_result"}
    if len(actual.columns) != len(set(actual.columns)) or len(actual.columns) != len(expected.columns):
        return {"passed": False, "reason": "columns", "expected": expected.columns, "actual": actual.columns}
    if column_mode == "names" and set(actual.columns) != set(expected.columns):
        return {"passed": False, "reason": "columns", "expected": expected.columns, "actual": actual.columns}
    if len(actual.rows) != len(expected.rows):
        return {"passed": False, "reason": "row_count", "expected": len(expected.rows), "actual": len(actual.rows)}
    if column_mode not in {"names", "values"}:
        raise ValueError(f"Unknown column_mode: {column_mode}")
    if column_mode == "values" and len(actual.columns) > 7:
        return {"passed": False, "reason": "column_alignment_not_covered"}

    alignments = (
        ([actual.columns.index(col) for col in expected.columns],)
        if column_mode == "names"
        else itertools.permutations(range(len(actual.columns)))
    )
    for positions in alignments:
        projected = [[row[i] for i in positions] for row in actual.rows]
        if rows_equal(projected, expected.rows, ordered):
            return {"passed": True, "reason": "matched", "column_alignment": list(positions)}
    return {"passed": False, "reason": "values"}


def compare_superset(actual: Table, expected: Table, ordered: bool = False) -> dict:
    """Read-only diagnostic: check if all expected columns appear with exact values inside a wider actual table."""
    if not actual.complete or not expected.complete:
        return {"superset_matched": False, "reason": "incomplete_result"}
    if len(actual.columns) <= len(expected.columns) or len(actual.columns) > 8:
        return {"superset_matched": False, "reason": "column_count_out_of_scope"}
    if len(actual.rows) != len(expected.rows):
        return {"superset_matched": False, "reason": "row_count"}
    if any(len(row) != len(actual.columns) for row in actual.rows):
        return {"superset_matched": False, "reason": "malformed_row"}
    k = len(expected.columns)
    for positions in itertools.permutations(range(len(actual.columns)), k):
        projected = [[row[i] for i in positions] for row in actual.rows]
        if rows_equal(projected, expected.rows, ordered):
            pos_set = set(positions)
            return {
                "superset_matched": True,
                "matched_columns": [actual.columns[i] for i in positions],
                "extra_columns": [c for idx, c in enumerate(actual.columns) if idx not in pos_set],
            }
    return {"superset_matched": False, "reason": "values"}


def classify_failure(record: dict, superset: dict | None = None) -> str:
    """Structured Error Taxonomy for non-passing evaluation cases (never alters primary pass/fail)."""
    if record.get("passed"):
        return "passed"
    reason = str(record.get("reason") or record.get("status") or "unknown")
    if reason == "budget_exhausted" or record.get("status") == "budget_exhausted":
        return "budget_exhausted"
    if "no_progress" in reason:
        return "loop_or_no_progress"
    if reason == "columns" and superset and superset.get("superset_matched"):
        return "extra_supporting_columns"
    if (record.get("unresolved_ambiguities", 0) > record.get("unresolved_covered", 0)) or record.get("unmatched_questions", 0) > 0:
        return "clarification_gap"
    return "calculation_mismatch"
