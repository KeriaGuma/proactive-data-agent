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
