
import pandas as pd
import sqlite3
import os

# Create database folder
os.makedirs("data", exist_ok=True)

# Connect to SQLite database
conn = sqlite3.connect("data/tata_play.db")

# Load cleaned CSV files
subscribers = pd.read_csv("data/cleaned/subscribers_clean.csv")
recharges = pd.read_csv("data/cleaned/recharges_clean.csv")
tickets = pd.read_csv("data/cleaned/tickets_clean.csv")

# Store data as SQLite tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
tickets.to_sql("tickets", conn, if_exists="replace", index=False)

# Check database tables
print("Database created successfully!")

tables = pd.read_sql(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print("\nTables in database:")
print(tables)

conn.close()
