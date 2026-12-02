
import sqlite3

conn = sqlite3.connect("data/tataplay.db")

queries = {
    "Q1 - Revenue by plan": """
        SELECT
            p.plan_id,
            p.plan_name,
            ROUND(SUM(r.amount_inr), 2) AS total_revenue
        FROM plans p
        JOIN subscribers s ON p.plan_id = s.plan_id
        JOIN recharges r ON s.subscriber_id = r.subscriber_id
        WHERE LOWER(r.status) = 'success'
        GROUP BY p.plan_id, p.plan_name
        ORDER BY total_revenue DESC
    """,

    "Q2 - Never successfully recharged": """
        SELECT
            s.subscriber_id,
            s.city,
            s.plan_id
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
            AND LOWER(r.status) = 'success'
        WHERE r.subscriber_id IS NULL
    """,

    "Q3 - City ranking": """
        SELECT
            city,
            COUNT(*) AS total_subscribers,
            RANK() OVER (
                ORDER BY COUNT(*) DESC
            ) AS city_rank,
            DENSE_RANK() OVER (
                ORDER BY COUNT(*) DESC
            ) AS dense_rank,
            ROW_NUMBER() OVER (
                ORDER BY COUNT(*) DESC, city
            ) AS row_num
        FROM subscribers
        GROUP BY city
        ORDER BY city_rank
    """,

    "Q4 - TP00010 running total": """
        SELECT
            subscriber_id,
            recharge_date,
            amount_inr,
            SUM(amount_inr) OVER (
                PARTITION BY subscriber_id
                ORDER BY recharge_date, recharge_id
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS running_total
        FROM recharges
        WHERE subscriber_id = 'TP00010'
        ORDER BY recharge_date, recharge_id
    """
}

from pathlib import Path

output = []

for title, query in queries.items():
    print("\n" + "=" * 55)
    print(title)
    print("=" * 55)

    cursor = conn.execute(query)
    rows = cursor.fetchall()
    columns = [description[0] for description in cursor.description]

    output.append("\n" + "=" * 55)
    output.append(title)
    output.append("=" * 55)
    output.append("Columns: " + ", ".join(columns))

    for row in rows:
        output.append(str(row))

    output.append("Total rows: " + str(len(rows)))

    for row in rows[:10]:
        print(row)

    print("Total rows:", len(rows))

conn.close()

Path("outputs").mkdir(exist_ok=True)

with open("outputs/sql_query_results.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(output))

print("\nSQL results saved to outputs/sql_query_results.txt")