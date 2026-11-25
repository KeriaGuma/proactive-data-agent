"""Shared DuckDB test warehouse fixture with realistic multi-state, multi-item, multi-payment rows."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pytest


@pytest.fixture()
def sample_warehouse(tmp_path: Path) -> str:
    db_path = tmp_path / "warehouse.duckdb"
    with duckdb.connect(str(db_path)) as c:
        c.execute(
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
                product_category_name VARCHAR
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

            INSERT INTO customers VALUES
                ('c1', 'u1', '01000', 'sao paulo', 'SP'),
                ('c2', 'u2', '20000', 'rio', 'RJ'),
                ('c3', 'u3', '30000', 'bh', 'MG'),
                ('c4', 'u1', '01000', 'sao paulo', 'SP');

            INSERT INTO sellers VALUES
                ('s_sp', '01000', 'sao paulo', 'SP'),
                ('s_pr', '80000', 'curitiba', 'PR');

            INSERT INTO products VALUES
                ('p_beauty', 'beleza_saude'),
                ('p_tech', 'informatica_acessorios');

            -- June 2018 & July 2018 valid orders + 1 canceled order
            INSERT INTO orders VALUES
                ('o1', 'c1', 'delivered', '2018-06-10 10:00:00', '2018-06-10 10:05:00', '2018-06-11 10:00:00', '2018-06-15 10:00:00', '2018-06-20 00:00:00'),
                ('o2', 'c2', 'delivered', '2018-06-15 12:00:00', '2018-06-15 12:05:00', '2018-06-18 12:00:00', '2018-06-25 12:00:00', '2018-06-22 00:00:00'),
                ('o3', 'c4', 'delivered', '2018-07-10 09:00:00', '2018-07-10 09:05:00', '2018-07-11 09:00:00', '2018-07-14 09:00:00', '2018-07-20 00:00:00'),
                ('o4', 'c3', 'delivered', '2018-07-18 14:00:00', '2018-07-18 14:10:00', '2018-07-19 14:00:00', '2018-07-22 14:00:00', '2018-07-28 00:00:00'),
                ('o_cancel', 'c1', 'canceled', '2018-07-20 10:00:00', NULL, NULL, NULL, '2018-07-30 00:00:00');

            -- o1 (SP, June): 2 items (100+10, 50+5 -> item_sales=150, gmv=165)
            -- o2 (RJ, June): 1 item (200+20 -> item_sales=200, gmv=220)
            -- o3 (SP, July): 1 item (300+30 -> item_sales=300, gmv=330)
            -- o4 (MG, July): 1 item (80+10 -> item_sales=80, gmv=90)
            -- o_cancel (SP, July, canceled): 999 (must be excluded by valid orders R3!)
            INSERT INTO order_items VALUES
                ('o1', 1, 'p_beauty', 's_sp', '2018-06-12 00:00:00', 100.00, 10.00),
                ('o1', 2, 'p_tech', 's_pr', '2018-06-12 00:00:00', 50.00, 5.00),
                ('o2', 1, 'p_beauty', 's_sp', '2018-06-17 00:00:00', 200.00, 20.00),
                ('o3', 1, 'p_beauty', 's_sp', '2018-07-13 00:00:00', 300.00, 30.00),
                ('o4', 1, 'p_tech', 's_pr', '2018-07-21 00:00:00', 80.00, 10.00),
                ('o_cancel', 1, 'p_beauty', 's_sp', '2018-07-22 00:00:00', 999.00, 1.00);

            -- o1 has 2 split payments (100 + 65 = 165) so raw JOIN with 2 items would 2x2 fan-out!
            INSERT INTO order_payments VALUES
                ('o1', 1, 'credit_card', 2, 100.00),
                ('o1', 2, 'voucher', 1, 65.00),
                ('o2', 1, 'boleto', 1, 220.00),
                ('o3', 1, 'credit_card', 3, 330.00),
                ('o4', 1, 'debit_card', 1, 90.00);

            INSERT INTO order_reviews VALUES
                ('r1', 'o1', 5, '2018-06-16 00:00:00', '2018-06-16 12:00:00'),
                ('r2', 'o2', 3, '2018-06-26 00:00:00', '2018-06-26 12:00:00'),
                ('r3', 'o3', 4, '2018-07-15 00:00:00', '2018-07-15 12:00:00');
            """
        )
    return str(db_path)
