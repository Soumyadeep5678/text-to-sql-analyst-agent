"""Schema + business glossary given to every agent. Shared by both pipelines so the
benchmark compares architectures, not prompts."""

SCHEMA_DOC = """SQLite database of an Indian online retailer. Money is in INR. Dates are ISO strings 'YYYY-MM-DD'.

customers(customer_id PK, name, city, state, region ['North','South','East','West'],
          segment ['Consumer','Small Business','Corporate'], signup_date)
products(product_id PK, name, category, sub_category, list_price)
    categories: Electronics (Phones, Laptops, Accessories), Home (Kitchen, Furniture),
                Fashion (Men, Women, Footwear), Books (Fiction, Non-fiction), Sports (Fitness)
orders(order_id PK, customer_id FK, order_date, status ['delivered','shipped','cancelled','returned'],
       channel ['web','app','store'])
order_items(order_item_id PK, order_id FK, product_id FK, quantity, unit_price, discount [fraction 0-0.3])

Business definitions (always apply these):
- Line revenue = quantity * unit_price * (1 - discount).
- Revenue = sum of line revenue over orders whose status is NOT 'cancelled' (returned orders still count).
- Number of orders = COUNT(DISTINCT order_id); cancelled orders are included unless the question says otherwise.
- Average order value (AOV) = revenue / number of non-cancelled orders.
- Use strftime('%Y', order_date) for years and strftime('%Y-%m', order_date) for months.
- Round money to 2 decimals in the final SELECT."""
