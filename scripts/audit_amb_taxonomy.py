"""Zero-cost retroactive Error Taxonomy & Superset diagnostic audit for saved eval directories."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from chatbi.contracts import Table
from chatbi.engine.database import Database
from chatbi.engine.storage import Store
from chatbi.guardrails.semantics import PROJECT_ROOT
from chatbi_eval.judge import classify_failure, compare_superset
from chatbi_eval.reference import reference_sql
from chatbi_eval.tasks import load_tasks


def audit_directory(run_dir: Path, database: str = str(PROJECT_ROOT / "var/olist.duckdb"), split: str = "dev") -> dict:
    tasks = {t["id"]: t for t in load_tasks(PROJECT_ROOT / "evaluation/frozen/v1", split, allow_test=(split == "test"))}
    rows = [json.loads(l) for l in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    db = Database(database)
    ord_cnt = int(db.execute("SELECT COUNT(*) AS n FROM orders").rows[0][0])
    if ord_cnt < 10_000:
        import sys
        print(
            f"[WARNING] Database {database!r} has only {ord_cnt} orders (synthetic demo DB). "
            "Superset SQL checks against full-Olist trajectories require the full Olist warehouse.",
            file=sys.stderr,
        )
    taxonomy = Counter()
    superset_hits = []
    for r in rows:
        sup = None
        if not r["passed"] and r.get("reason") == "columns":
            t = tasks[r["id"]]
            arm_dir = run_dir / r["arm"] / r["id"]
            state_db = arm_dir / "state.sqlite" if (arm_dir / "state.sqlite").exists() else (run_dir / r["id"] / "state.sqlite")
            if state_db.exists():
                store = Store(state_db)
                sid = f"{r['id']}-{r['version']}-{r['arm']}"
                st = store.load(sid)
                if st and st.final and st.final.get("artifact"):
                    stored = store.get(sid, st.final["artifact"])
                    actual = Table.model_validate(stored["table"])
                    expected = db.execute(reference_sql(t["sql"], db.dialect))
                    sup = compare_superset(actual, expected, t.get("order", False))
                    if sup.get("superset_matched"):
                        superset_hits.append({
                            "id": r["id"],
                            "matched_columns": sup["matched_columns"],
                            "extra_columns": sup["extra_columns"],
                        })
        taxonomy[classify_failure(r, sup)] += 1
    strict_passed = sum(1 for r in rows if r["passed"])
    superset_total = strict_passed + len(superset_hits)
    return {
        "directory": str(run_dir),
        "total": len(rows),
        "strict_passed": strict_passed,
        "strict_accuracy_pct": round(strict_passed / len(rows) * 100, 1) if rows else 0.0,
        "extra_supporting_columns_exact_value_hits": len(superset_hits),
        "diagnostic_strict_plus_superset": superset_total,
        "diagnostic_strict_plus_superset_pct": round(superset_total / len(rows) * 100, 1) if rows else 0.0,
        "taxonomy": dict(taxonomy),
        "superset_hits": superset_hits,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = {d.name: audit_directory(d, split=args.split) for d in args.dirs}
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
