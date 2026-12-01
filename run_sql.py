
import sqlite3
import pandas as pd

# Connect to database
conn = sqlite3.connect("data/tata_play.db")

# Query 1: Total subscribers
query1 = "SELECT COUNT(*) AS total_subscribers FROM subscribers"
print("Total Subscribers:")
print(pd.read_sql_query(query1, conn))

# Query 2: City-wise subscriber count
query2 = """
SELECT city, COUNT(*) AS total
FROM subscribers
GROUP BY city
ORDER BY total DESC
"""
print("\nCity-wise Subscribers:")
print(pd.read_sql_query(query2, conn))

# Query 3: Recharge status count
query3 = """
SELECT status, COUNT(*) AS total
FROM recharges
GROUP BY status
"""
print("\nRecharge Status:")
print(pd.read_sql_query(query3, conn))

# Query 4: Ticket category count
query4 = """
SELECT true_category, COUNT(*) AS total
FROM tickets
GROUP BY true_category
"""
print("\nTicket Categories:")
print(pd.read_sql_query(query4, conn))


# Query 5: Churn analysis
query5 = """
SELECT
    churned,
    COUNT(*) AS total_subscribers
FROM subscribers
GROUP BY churned
"""

print("\nChurn Analysis:")
print(pd.read_sql_query(query5, conn))

# Query 6: Churn percentage
query6 = """
SELECT
    ROUND(
        100.0 * SUM(churned) / COUNT(*), 2
    ) AS churn_percentage
FROM subscribers
"""

print("\nChurn Percentage:")
print(pd.read_sql_query(query6, conn))
conn.close()