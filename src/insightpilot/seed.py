"""Create the demo SQLite warehouse (deterministic, ~3k orders across 2025-2026).

Run:  python -m insightpilot.seed   (also runs automatically on first start)
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from .config import get_settings

SCHEMA = """
CREATE TABLE regions   (region_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE products  (product_id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, unit_price REAL NOT NULL);
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
                        segment TEXT NOT NULL, region_id INTEGER NOT NULL REFERENCES regions(region_id));
CREATE TABLE orders    (order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                        order_date TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE order_items (order_id INTEGER NOT NULL REFERENCES orders(order_id), product_id INTEGER NOT NULL REFERENCES products(product_id),
                        quantity INTEGER NOT NULL, unit_price REAL NOT NULL, discount REAL NOT NULL DEFAULT 0);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
"""

REGIONS = ["North America", "Europe", "APAC", "Middle East", "Latin America"]
PRODUCTS = [
    ("Insight Cloud Basic", "Software", 49.0), ("Insight Cloud Pro", "Software", 199.0),
    ("Insight Cloud Enterprise", "Software", 899.0), ("Data Connector Pack", "Add-on", 79.0),
    ("AI Assistant Seat", "Add-on", 30.0), ("Onboarding Workshop", "Services", 1500.0),
    ("Premium Support", "Services", 400.0), ("Edge Gateway", "Hardware", 650.0),
]
SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
STATUSES = ["completed"] * 8 + ["cancelled", "refunded"]


def build(db_path: Path, seed: int = 42) -> None:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO regions VALUES (?,?)", list(enumerate(REGIONS, 1)))
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", [(i, *p) for i, p in enumerate(PRODUCTS, 1)])
    customers = []
    for cid in range(1, 301):
        seg = rng.choices(SEGMENTS, weights=[6, 3, 1])[0]
        customers.append((cid, f"Customer {cid:03d}", f"customer{cid:03d}@example.com", seg, rng.randint(1, len(REGIONS))))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    start = date(2025, 1, 1)
    oid = 0
    items = []
    orders = []
    for day in range(700):
        d = start + timedelta(days=day)
        for _ in range(rng.randint(2, 7)):
            oid += 1
            cust = rng.choice(customers)
            orders.append((oid, cust[0], d.isoformat(), rng.choice(STATUSES)))
            for _ in range(rng.randint(1, 3)):
                pid = rng.randint(1, len(PRODUCTS))
                qty = rng.randint(1, 5) * (3 if cust[3] == "Enterprise" else 1)
                disc = rng.choice([0, 0, 0, 0.05, 0.1, 0.15])
                items.append((oid, pid, qty, PRODUCTS[pid - 1][2], disc))
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
    con.commit()
    con.close()
    print(f"seeded {db_path} with {oid} orders and {len(items)} order lines")


def ensure_db(db_path: Path) -> None:
    if not Path(db_path).exists():
        build(db_path)


if __name__ == "__main__":
    build(get_settings().db_path)
