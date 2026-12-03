
import pandas as pd
import sqlite3
import os

os.makedirs("data", exist_ok=True)

# Connect to the database used by SQL checks
conn = sqlite3.connect("data/tataplay.db")

# Load cleaned CSV files
subscribers = pd.read_csv("data/cleaned/subscribers_clean.csv")
recharges = pd.read_csv("data/cleaned/recharges_clean.csv")
tickets = pd.read_csv("data/cleaned/tickets_clean.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Create database tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
tickets.to_sql("tickets", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

# Verify tables
tables = pd.read_sql(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name",
    conn
)

print("Database created successfully!")
print("\nTables in database:")
print(tables)

conn.close()
