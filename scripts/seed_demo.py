"""Zero-dependency synthetic Olist warehouse generator for instant 30-second local showcase.

Creates `var/demo_olist.duckdb` (or a specified path) with realistic multi-table e-commerce data:
- 9 standard Olist tables with exact column types (`DECIMAL(18,2)` money fields)
- Multi-tenant buyer states (`SP`, `RJ`, `MG`, `ES`) + restricted PII columns (`customer_zip_code_prefix`)
- 1:N multi-item and multi-payment orders (demonstrating Chasm Trap fan-out protection)
- Planted 2018-07 -> 2018-08 GMV drop driven specifically by `(buyer_state='SP', category='cama_mesa_banho')`
- Planted 2017-11 -> 2017-12 Black Friday post-promo drop (demonstrating Ontology Alert Suppression)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def seed_demo_warehouse(output_path: Path, *, overwrite: bool = False) -> dict:
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Database already exists: {output_path} (pass --overwrite to recreate)")
        output_path.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(output_path))
    con.execute(
        """
        CREATE TABLE customers (
            customer_id VARCHAR,
            customer_unique_id VARCHAR,
            customer_zip_code_prefix VARCHAR,
            customer_city VARCHAR,
            customer_state VARCHAR
        );
        CREATE TABLE sellers (
            seller_id VARCHAR,
            seller_zip_code_prefix VARCHAR,
            seller_city VARCHAR,
            seller_state VARCHAR
        );
        CREATE TABLE products (
            product_id VARCHAR,
            product_category_name VARCHAR,
            product_weight_g INTEGER
        );
        CREATE TABLE product_category_name_translation (
            product_category_name VARCHAR,
            product_category_name_english VARCHAR
        );
        CREATE TABLE orders (
            order_id VARCHAR,
            customer_id VARCHAR,
            order_status VARCHAR,
            order_purchase_timestamp TIMESTAMP,
            order_approved_at TIMESTAMP,
            order_delivered_carrier_date TIMESTAMP,
            order_delivered_customer_date TIMESTAMP,
            order_estimated_delivery_date TIMESTAMP
        );
        CREATE TABLE order_items (
            order_id VARCHAR,
            order_item_id INTEGER,
            product_id VARCHAR,
            seller_id VARCHAR,
            shipping_limit_date TIMESTAMP,
            price DECIMAL(18,2),
            freight_value DECIMAL(18,2)
        );
        CREATE TABLE order_payments (
            order_id VARCHAR,
            payment_sequential INTEGER,
            payment_type VARCHAR,
            payment_installments INTEGER,
            payment_value DECIMAL(18,2)
        );
        CREATE TABLE order_reviews (
            review_id VARCHAR,
            order_id VARCHAR,
            review_score INTEGER,
            review_comment_title VARCHAR,
            review_comment_message VARCHAR,
            review_creation_date TIMESTAMP,
            review_answer_timestamp TIMESTAMP
        );
        CREATE TABLE geolocation (
            geolocation_zip_code_prefix VARCHAR,
            geolocation_lat DOUBLE,
            geolocation_lng DOUBLE,
            geolocation_city VARCHAR,
            geolocation_state VARCHAR
        );

        INSERT INTO sellers VALUES
            ('s_sp_1', '01001', 'sao paulo', 'SP'),
            ('s_rj_1', '20010', 'rio de janeiro', 'RJ'),
            ('s_mg_1', '30110', 'belo horizonte', 'MG');

        INSERT INTO products VALUES
            ('p_home', 'cama_mesa_banho', 1200),
            ('p_health', 'beleza_saude', 450),
            ('p_sport', 'esporte_lazer', 800),
            ('p_tech', 'informatica_acessorios', 600);

        INSERT INTO product_category_name_translation VALUES
            ('cama_mesa_banho', 'bed_bath_table'),
            ('beleza_saude', 'health_beauty'),
            ('esporte_lazer', 'sports_leisure'),
            ('informatica_acessorios', 'computers_accessories');

        INSERT INTO geolocation VALUES
            ('01001', -23.55, -46.63, 'sao paulo', 'SP'),
            ('20010', -22.90, -43.17, 'rio de janeiro', 'RJ'),
            ('30110', -19.91, -43.93, 'belo horizonte', 'MG');
        """
    )

    states = [
        ("SP", "01001", "sao paulo"),
        ("RJ", "20010", "rio de janeiro"),
        ("MG", "30110", "belo horizonte"),
        ("ES", "29010", "vitoria"),
    ]
    for idx in range(1, 121):
        st, zc, city = states[idx % len(states)]
        con.execute(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
            [f"cust_{idx:04d}", f"uniq_{(idx % 85) + 1:04d}", zc, city, st],
        )

    order_seq = 0

    def add_order(
        ts_date: str,
        cust_idx: int,
        prod_id: str,
        seller_id: str,
        price: float,
        freight: float,
        status: str = "delivered",
        split_payment: bool = False,
        late: bool = False,
        score: int = 5,
        rev_title: str = "ok",
        rev_msg: str = "Produto entregue no prazo / 准时送达体验良好",
    ):
        nonlocal order_seq
        order_seq += 1
        oid = f"ord_{order_seq:05d}"
        cid = f"cust_{cust_idx:04d}"
        deliv_day = ts_date if not late else ts_date[:8] + "28"
        est_day = ts_date[:8] + "24"
        con.execute(
            "INSERT INTO orders VALUES (?, ?, ?, CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP))",
            [
                oid,
                cid,
                status,
                f"{ts_date} 10:00:00",
                f"{ts_date} 10:15:00",
                f"{ts_date} 16:00:00",
                f"{deliv_day} 14:00:00",
                f"{est_day} 23:59:59",
            ],
        )
        con.execute(
            "INSERT INTO order_items VALUES (?, 1, ?, ?, CAST(? AS TIMESTAMP), ?, ?)",
            [oid, prod_id, seller_id, f"{ts_date} 20:00:00", price, freight],
        )
        total = round(price + freight, 2)
        if split_payment:
            v1 = round(total * 0.7, 2)
            v2 = round(total - v1, 2)
            con.execute("INSERT INTO order_payments VALUES (?, 1, 'credit_card', 2, ?)", [oid, v1])
            con.execute("INSERT INTO order_payments VALUES (?, 2, 'voucher', 1, ?)", [oid, v2])
        else:
            con.execute("INSERT INTO order_payments VALUES (?, 1, 'credit_card', 1, ?)", [oid, total])
        con.execute(
            "INSERT INTO order_reviews VALUES (?, ?, ?, ?, ?, CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP))",
            [f"rev_{order_seq:05d}", oid, score, rev_title, rev_msg, f"{ts_date} 18:00:00", f"{ts_date} 21:00:00"],
        )

    # 1. Black Friday 2017-11 spike vs 2017-12 callback (delta > 50,000 BRL for Ontology Alert Suppression showcase)
    for day in range(1, 29):
        d = f"{day:02d}"
        add_order(f"2017-11-{d}", 4, "p_home", "s_sp_1", 4000.0, 40.0)
        add_order(f"2017-12-{d}", 4, "p_home", "s_sp_1", 1800.0, 20.0)

    # 2. Multi-month historical baseline (2018-03, 2018-04, 2018-05) for Dynamic Z-Score & Masked Subspace Spotlight
    #    Note: 2018-05 -> 2018-06 is planted so macro GMV stays nearly flat (~0.0% change: 57,913 -> 57,565),
    #    while RJ beleza_saude plunges -48% (1,000 -> 520/day) masked by SP cama_mesa_banho growth (635 -> 1,100/day)!
    for m_str, sp_p, rj_p, mg_p in [
        ("2018-03", 1380.0, 530.0, 345.0),
        ("2018-04", 1420.0, 535.0, 348.0),
        ("2018-05", 635.0, 1000.0, 340.0),
    ]:
        for day in range(1, 30):
            d = f"{day:02d}"
            add_order(f"{m_str}-{d}", 4, "p_home", "s_sp_1", sp_p, 20.0)
            add_order(f"{m_str}-{d}", 1, "p_health", "s_rj_1", rj_p, 15.0)
            add_order(f"{m_str}-{d}", 2, "p_sport", "s_mg_1", mg_p, 12.0)

    # 3. Full 2018-06, 2018-07, and 2018-08 daily coverage (29 days each >= 28-day Data Health Gate)
    for day in range(1, 30):
        d = f"{day:02d}"
        # 2018-06: macro matches 2018-05 (~57.6k vs ~57.9k, -0.6%), masking RJ -48% crash due to RJ logistics delay!
        rj_late = day > 15
        add_order(f"2018-06-{d}", 4, "p_home", "s_sp_1", 1100.0, 20.0, split_payment=(day % 3 == 0))
        add_order(
            f"2018-06-{d}",
            1,
            "p_health",
            "s_rj_1",
            520.0,
            15.0,
            late=rj_late,
            score=2 if rj_late else 5,
            rev_title="atraso" if rj_late else "ok",
            rev_msg="Atraso na entrega no RJ / 里约干线物流严重延误导致差评" if rj_late else "ok",
        )
        add_order(f"2018-06-{d}", 2, "p_sport", "s_mg_1", 340.0, 12.0)

        # 2018-07 strong SP cama_mesa_banho
        add_order(f"2018-07-{d}", 4, "p_home", "s_sp_1", 1450.0, 20.0, split_payment=(day % 2 == 0))
        add_order(f"2018-07-{d}", 1, "p_health", "s_rj_1", 540.0, 15.0)
        add_order(f"2018-07-{d}", 2, "p_sport", "s_mg_1", 350.0, 12.0)
        add_order(f"2018-07-{d}", 3, "p_tech", "s_sp_1", 260.0, 10.0)

        # 2018-08 sharp drop concentrated in SP -> cama_mesa_banho (-55%), accompanied by late deliveries & damaged package complaints!
        sp_aug_issue = day > 18
        add_order(
            f"2018-08-{d}",
            4,
            "p_home",
            "s_sp_1",
            620.0,
            20.0,
            late=sp_aug_issue,
            score=2 if sp_aug_issue else 5,
            rev_title="atraso e avaria" if sp_aug_issue else "ok",
            rev_msg="Entrega atrasada e embalagem avariada / 物流超时未达且家居外包装破损" if sp_aug_issue else "ok",
        )
        add_order(f"2018-08-{d}", 1, "p_health", "s_rj_1", 535.0, 15.0)
        add_order(f"2018-08-{d}", 2, "p_sport", "s_mg_1", 355.0, 12.0)
        add_order(f"2018-08-{d}", 3, "p_tech", "s_sp_1", 265.0, 10.0)

        # Canceled noise orders (must be excluded by R3 mandatory_entity_filter!)
        if day % 7 == 0:
            add_order(f"2018-08-{d}", 4, "p_home", "s_sp_1", 9999.0, 0.0, status="canceled")

    counts = {
        tbl: con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0]
        for tbl in ("orders", "order_items", "order_payments", "customers", "order_reviews")
    }
    con.close()
    return {"database": str(output_path), "rows": counts}


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic Olist DuckDB for instant local demo")
    p.add_argument("--output", type=Path, default=Path("var/olist.duckdb"))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    summary = seed_demo_warehouse(args.output, overwrite=args.overwrite)
    print(f"Seeded demo warehouse at {summary['database']}: {summary['rows']}")


if __name__ == "__main__":
    main()
