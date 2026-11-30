"""Build a deterministic synthetic retail database (Indian e-commerce) in SQLite.

    python -m sql_analyst.seed            # writes data/retail.db

Same seed → same rows → gold answers in the eval set never drift.
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SEED = 42
N_CUSTOMERS = 400
N_ORDERS = 4000
START, END = date(2025, 1, 1), date(2026, 6, 30)

CITIES = [
    ("Mumbai", "Maharashtra", "West"), ("Pune", "Maharashtra", "West"),
    ("Ahmedabad", "Gujarat", "West"), ("Delhi", "Delhi", "North"),
    ("Jaipur", "Rajasthan", "North"), ("Lucknow", "Uttar Pradesh", "North"),
    ("Bengaluru", "Karnataka", "South"), ("Hyderabad", "Telangana", "South"),
    ("Chennai", "Tamil Nadu", "South"), ("Kochi", "Kerala", "South"),
    ("Kolkata", "West Bengal", "East"), ("Bhubaneswar", "Odisha", "East"),
]
SEGMENTS = [("Consumer", 0.7), ("Small Business", 0.2), ("Corporate", 0.1)]
CATALOG = {
    ("Electronics", "Phones"): [("Aurora 5G", 18999), ("Nimbus Lite", 11499), ("Vertex Pro", 42999), ("Pixelate 8", 27999)],
    ("Electronics", "Laptops"): [("AirBook 14", 54999), ("WorkMate 15", 38999), ("GameForge 16", 89999)],
    ("Electronics", "Accessories"): [("USB-C Cable", 349), ("Wireless Mouse", 799), ("Power Bank 20k", 1899), ("Earbuds Neo", 2499), ("Laptop Sleeve", 999)],
    ("Home", "Kitchen"): [("Steel Pressure Cooker", 2199), ("Mixer Grinder", 3499), ("Non-stick Tawa", 899), ("Electric Kettle", 1299)],
    ("Home", "Furniture"): [("Study Table", 6999), ("Ergo Chair", 9499), ("Bookshelf", 4599)],
    ("Fashion", "Men"): [("Cotton Kurta", 1199), ("Denim Jeans", 1799), ("Formal Shirt", 1399)],
    ("Fashion", "Women"): [("Silk Saree", 4999), ("Kurti Set", 1599), ("Palazzo Pants", 999)],
    ("Fashion", "Footwear"): [("Running Shoes", 3299), ("Leather Sandals", 1499), ("Kolhapuri Chappal", 899)],
    ("Books", "Fiction"): [("The River Tales", 399), ("Monsoon Nights", 349)],
    ("Books", "Non-fiction"): [("Data for Everyone", 599), ("Startup India Playbook", 499), ("Python in Practice", 699)],
    ("Sports", "Fitness"): [("Yoga Mat", 799), ("Dumbbell Set", 2999), ("Cricket Bat", 3999)],
}
FIRST = ["Aarav", "Diya", "Ishaan", "Ananya", "Kabir", "Meera", "Rohan", "Priya", "Arjun", "Sneha",
         "Vikram", "Neha", "Aditya", "Kavya", "Siddharth", "Pooja", "Rahul", "Asha", "Karan", "Riya"]
LAST = ["Sharma", "Iyer", "Patel", "Das", "Reddy", "Nair", "Gupta", "Mehta", "Singh", "Mohanty",
        "Banerjee", "Rao", "Kulkarni", "Joshi", "Khan"]

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    state TEXT NOT NULL,
    region TEXT NOT NULL,            -- North / South / East / West
    segment TEXT NOT NULL,           -- Consumer / Small Business / Corporate
    signup_date TEXT NOT NULL        -- ISO date
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    sub_category TEXT NOT NULL,
    list_price REAL NOT NULL         -- INR
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,        -- ISO date
    status TEXT NOT NULL,            -- delivered / shipped / cancelled / returned
    channel TEXT NOT NULL            -- web / app / store
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,        -- INR, price actually charged before discount
    discount REAL NOT NULL           -- fraction, 0.0 - 0.3
);
-- Sensitive table: exists in the database but is NOT on the agents' allow-list.
CREATE TABLE employee_salaries (
    employee_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    salary_inr REAL NOT NULL
);
"""


def _weighted(rng: random.Random, pairs):
    return rng.choices([p for p, _ in pairs], weights=[w for _, w in pairs])[0]


def _rand_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randrange((end - start).days + 1))


def build(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(SEED)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        city, state, region = rng.choice(CITIES)
        signup = _rand_date(rng, date(2023, 1, 1), date(2026, 5, 31))
        customers.append((cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", city, state, region,
                          _weighted(rng, SEGMENTS), signup.isoformat()))
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", customers)

    products, pid = [], 0
    for (cat, sub), items in CATALOG.items():
        for name, price in items:
            pid += 1
            products.append((pid, name, cat, sub, float(price)))
    conn.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)

    # Festive-season bump (Oct-Nov) and app channel growing over time
    days = [(START + timedelta(days=i)) for i in range((END - START).days + 1)]
    day_weights = [2.2 if d.month in (10, 11) else 1.0 for d in days]
    orders, items, item_id = [], [], 0
    for oid in range(1, N_ORDERS + 1):
        cust = rng.choice(customers)
        signup = date.fromisoformat(cust[6])
        d = rng.choices(days, weights=day_weights)[0]
        if d < signup:
            d = _rand_date(rng, max(signup, START), END) if signup <= END else END
        app_share = 0.35 + 0.25 * ((d - START).days / (END - START).days)
        channel = _weighted(rng, [("app", app_share), ("web", 0.85 - app_share), ("store", 0.15)])
        recent = (END - d).days < 10
        status = "shipped" if recent and rng.random() < 0.6 else _weighted(
            rng, [("delivered", 0.86), ("cancelled", 0.08), ("returned", 0.06)])
        orders.append((oid, cust[0], d.isoformat(), status, channel))
        for _ in range(rng.choices([1, 2, 3, 4], weights=[55, 28, 12, 5])[0]):
            item_id += 1
            p = rng.choice(products)
            qty = rng.choices([1, 2, 3, 5], weights=[75, 17, 6, 2])[0]
            if cust[5] == "Corporate":
                qty *= rng.choice([1, 2, 4])
            discount = rng.choice([0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
            price = round(p[4] * rng.uniform(0.95, 1.0), 2)
            items.append((item_id, oid, p[0], qty, price, discount))
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)

    conn.executemany(
        "INSERT INTO employee_salaries VALUES (?,?,?)",
        [(i, f"{rng.choice(FIRST)} {rng.choice(LAST)}", float(rng.randrange(400_000, 4_000_000, 1000)))
         for i in range(1, 41)],
    )
    conn.commit()
    conn.close()
    return path


if __name__ == "__main__":
    from sql_analyst.config import get_settings

    p = build(get_settings().db_path)
    print(f"Wrote {p}")
