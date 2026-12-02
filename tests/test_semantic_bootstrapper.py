"""Tests for Verifiable RSI AutoSemanticBootstrapper: implicit 1:N FK discovery, data quirks, and PII redaction."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from chatbi.ontology.bootstrapper import (
    AutoSemanticBootstrapper,
    lookup_verified_semantics,
    render_rsi_directory_index,
    render_semantic_cards_for_prompt,
)


def test_bootstrapper_discovers_implicit_fk_and_data_quirks(tmp_path: Path):
    db_file = tmp_path / "dirty_warehouse.sqlite"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER,
            region TEXT,
            email TEXT
        );
        INSERT INTO customers VALUES
            (1, 'SP', 'a@test.com'),
            (2, 'RJ', 'b@test.com'),
            (3, 'MG', 'c@test.com');

        -- Deliberately NO physical FOREIGN KEY declared, plus dirty text formats!
        CREATE TABLE deliveries (
            delivery_id INTEGER,
            customer_id INTEGER,
            delivery_date TEXT,
            distance TEXT,
            status TEXT
        );
        INSERT INTO deliveries VALUES
            (101, 1, '15/07/2018', '25.5 km', 'delivered'),
            (102, 1, '16/07/2018', '12.0 km', 'delivered'),
            (103, 2, '18/07/2018', 'null',    'canceled'),
            (104, 3, '20/07/2018', '8.2 km',  'delivered');
        """
    )
    conn.commit()
    conn.close()

    out_yaml = tmp_path / "auto_semantics.yaml"
    boot = AutoSemanticBootstrapper(db_file)
    doc = boot.bootstrap(save_yaml=out_yaml)

    assert out_yaml.exists()
    assert doc["stats"]["table_count"] == 2
    assert doc["stats"]["verified_implicit_fks"] >= 1

    # 1. Implicit N:1 FK discovered from deliveries.customer_id -> customers.customer_id
    deliv = doc["entities"]["deliveries"]
    assert deliv["primary_key"] == ["delivery_id"]
    fks = deliv["foreign_keys"]
    assert any(
        fk["column"] == "customer_id"
        and fk["target_table"] == "customers"
        and fk["cardinality"] == "N:1"
        for fk in fks
    )

    # 2. Data quirks detected: pseudo-null 'null', non-ISO DD/MM/YYYY date, unit-suffixed '25.5 km'
    quirk_kinds = {q["kind"] for q in deliv["data_quirks"]}
    assert "pseudo_null_strings" in quirk_kinds
    assert "non_iso_date:DMY_SLASH" in quirk_kinds
    assert "unit_suffixed_numeric_text" in quirk_kinds

    # 3. PII column (email) redacted in sample_rows and excluded from top_enums
    cust = doc["entities"]["customers"]
    assert "email" not in cust["top_enums"]
    assert cust["sample_rows"][0]["email"] == "[REDACTED_PII]"

    # 4. Prompt card renders cleanly
    card = render_semantic_cards_for_prompt(doc, ["deliveries", "customers"])
    assert "DATA_QUIRKS_WARNINGS" in card
    assert "verified_joins" in card


def test_bootstrapper_v2_verifies_and_falsifies_llm_hypotheses(tmp_path: Path):
    import json
    from chatbi.models import Reply

    db_file = tmp_path / "rsi_v2_test.sqlite"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id TEXT,
            customer_unique_id TEXT,
            tier INTEGER
        );
        INSERT INTO customers VALUES
            ('c1', 'u1', 1), ('c2', 'u1', 1), ('c3', 'u2', 2);

        CREATE TABLE events (
            match_id INTEGER,
            ball_id INTEGER,
            duration TEXT
        );
        INSERT INTO events VALUES
            (1, 1, '12:30'), (1, 2, '05:00'), (2, 1, '08:15');

        CREATE TABLE scores (
            match_id INTEGER,
            ball_id INTEGER,
            runs INTEGER
        );
        INSERT INTO scores VALUES
            (1, 1, 4), (1, 2, 6), (2, 1, 1);
        """
    )
    conn.commit()
    conn.close()

    class FakeFlagshipModel:
        def complete(self, messages, tools, **kwargs):
            payload = {
                "composite_joins": [
                    {
                        "left_table": "scores",
                        "left_cols": ["match_id", "ball_id"],
                        "right_table": "events",
                        "right_cols": ["match_id", "ball_id"],
                        "note": "Ball-level composite key",
                    },
                    {
                        "left_table": "scores",
                        "left_cols": ["match_id", "nonexistent_col"],
                        "right_table": "events",
                        "right_cols": ["match_id", "ball_id"],
                        "note": "Hallucinated join should be rejected",
                    },
                ],
                "grain_rules": [
                    {
                        "kind": "surrogate_vs_business_key",
                        "table": "customers",
                        "surrogate_col": "customer_id",
                        "business_col": "customer_unique_id",
                        "guidance": "Count unique customers via customer_unique_id, not customer_id.",
                    },
                    {
                        "kind": "surrogate_vs_business_key",
                        "table": "customers",
                        "surrogate_col": "customer_unique_id",
                        "business_col": "customer_id",
                        "guidance": "Reversed direction should be falsified",
                    },
                ],
                "cleaning_recipes": [
                    {
                        "table": "events",
                        "column": "duration",
                        "target_type": "numeric",
                        "sql_expr": "CAST(substr(duration,1,instr(duration,':')-1) AS INTEGER)*60 + CAST(substr(duration,instr(duration,':')+1) AS INTEGER)",
                        "guidance": "Parse MM:SS into seconds",
                    },
                    {
                        "table": "events",
                        "column": "duration",
                        "target_type": "numeric",
                        "sql_expr": "SELECT 1",
                        "guidance": "Unsafe subquery must be rejected",
                    },
                ],
                "value_semantics": [
                    {
                        "table": "customers",
                        "column": "tier",
                        "verified_values": ["1", "2", "999"],
                        "guidance": "1=standard, 2=vip",
                    }
                ],
            }
            return Reply(message={"role": "assistant", "content": json.dumps(payload)}, tokens=120)

    boot = AutoSemanticBootstrapper(db_file, model=FakeFlagshipModel())
    doc = boot.bootstrap(save_yaml=tmp_path / "auto_semantics_v2.yaml")

    assert doc["version"] == "auto-rsi-v2"
    assert doc["stats"]["verified_composite_joins"] == 1
    assert doc["stats"]["verified_grain_rules"] == 1
    assert doc["stats"]["verified_cleaning_recipes"] == 1
    assert doc["stats"]["verified_value_semantics"] == 1
    assert doc["stats"]["rejected_hypotheses_count"] >= 3

    # Hallucinated value '999' must be stripped while real '1','2' remain
    val_sem = doc["entities"]["customers"]["value_semantics"][0]
    assert val_sem["verified_values"] == ["1", "2"]

    # Verified SQL recipe includes real raw -> parsed proof
    rec = doc["entities"]["events"]["cleaning_recipes"][0]
    assert rec["parse_rate"] == 1.0
    assert any("750" in ex for ex in rec["verified_examples"])

    card = render_semantic_cards_for_prompt(doc, ["customers", "events", "scores"])
    assert "VERIFIED_COMPOSITE_JOINS" in card
    assert "VERIFIED_GRAIN_TRAPS" in card
    assert "VERIFIED_SQL_RECIPES" in card
    assert "VERIFIED_VALUE_SEMANTICS" in card

    # Pull-mode progressive disclosure: compact directory index omits column prose, lookup filters precisely
    idx = render_rsi_directory_index(doc, ["customers", "events", "scores"])
    assert "lookup_verified_semantics" in idx
    assert "customers(grain_traps:1, value_codes:1)" in idx
    assert "events(composite_joins:1, sql_recipes:1)" in idx
    assert "customer_unique_id" not in idx  # no column anchoring in index!

    pulled = lookup_verified_semantics(doc, "events", ["duration"])
    assert pulled["ok"] is True
    assert len(pulled["verified_sql_recipes"]) == 1
    assert "verified_composite_joins" not in pulled  # filtered out by columns=['duration']

    pulled_all = lookup_verified_semantics(doc, "scores")
    assert pulled_all["ok"] is True
    assert len(pulled_all["verified_composite_joins"]) == 1

    missing = lookup_verified_semantics(doc, "nonexistent_table")
    assert missing["ok"] is False


def test_cli_bootstrap_semantics_subcommand(tmp_path: Path, capsys, monkeypatch):
    import json
    from chatbi.cli import main as cli_main

    monkeypatch.setattr("chatbi.cli.load_dotenv", lambda *a, **kw: False)

    db_file = tmp_path / "cli_demo.sqlite"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE products (product_id INTEGER, name TEXT);
        INSERT INTO products VALUES (1, 'A'), (2, 'B');
        CREATE TABLE sales (sale_id INTEGER, product_id INTEGER, amount TEXT);
        INSERT INTO sales VALUES (10, 1, '12.5 usd'), (11, 2, 'null');
        """
    )
    conn.commit()
    conn.close()

    out_yaml = tmp_path / "out_semantics.yaml"
    cli_main(["bootstrap-semantics", "--sqlite-db", str(db_file), "--output", str(out_yaml)])
    captured = json.loads(capsys.readouterr().out)

    assert out_yaml.exists()
    assert captured["database"] == "cli_demo"
    assert captured["stats"]["table_count"] == 2
    assert captured["stats"]["verified_implicit_fks"] >= 1
