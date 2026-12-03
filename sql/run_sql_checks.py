
import sqlite3
from pathlib import Path

conn = sqlite3.connect("data/tataplay.db")

queries = {
    "Q1 - Revenue by plan": """
        SELECT
            p.plan_id,
            p.plan_name,
            ROUND(SUM(r.amount_inr), 2) AS total_revenue,
            ROUND(AVG(r.amount_inr), 2) AS average_recharge,
            COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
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
        ORDER BY s.subscriber_id
    """,

    "Q3 - City ranking": """
        WITH subscriber_revenue AS (
            SELECT
                s.subscriber_id,
                s.city,
                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(r.status) = 'success'
                            THEN r.amount_inr
                            ELSE 0
                        END
                    ), 0
                ) AS total_recharge
            FROM subscribers s
            LEFT JOIN recharges r
                ON s.subscriber_id = r.subscriber_id
            GROUP BY s.subscriber_id, s.city
        )
        SELECT
            subscriber_id,
            city,
            total_recharge,
            RANK() OVER (
                PARTITION BY city
                ORDER BY total_recharge DESC
            ) AS city_rank,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY total_recharge DESC
            ) AS dense_rank,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY total_recharge DESC, subscriber_id
            ) AS row_num
        FROM subscriber_revenue
        ORDER BY city, city_rank, subscriber_id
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
          AND recharge_date <= '2026-02-28'
        ORDER BY recharge_date, recharge_id
    """
}

output = []

for title, query in queries.items():
    print("\n" + "=" * 55)
    print(title)
    print("=" * 55)

    cursor = conn.execute(query)
    rows = cursor.fetchall()
    columns = [description[0] for description in cursor.description]

    output.extend([
        "\n" + "=" * 55,
        title,
        "=" * 55,
        "Columns: " + ", ".join(columns)
    ])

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
