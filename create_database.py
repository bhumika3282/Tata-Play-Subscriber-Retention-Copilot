
import pandas as pd
import sqlite3
import os

os.makedirs("data", exist_ok=True)

# Connect to the required database
conn = sqlite3.connect("data/tataplay.db")

try:
    # Load assignment-required cleaned CSV files
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")
    plans = pd.read_csv("data/clean/plans.csv")

    # Create required database tables
    subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
    recharges.to_sql("recharges", conn, if_exists="replace", index=False)
    plans.to_sql("plans", conn, if_exists="replace", index=False)

    print("Database created successfully!")

    # Verify table names and row counts
    for table in ["subscribers", "recharges", "plans"]:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]
        print(f"{table}: {count} rows")

finally:
    conn.close()
