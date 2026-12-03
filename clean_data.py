
import pandas as pd
import os

# Create output folder
os.makedirs("data/cleaned", exist_ok=True)

# Load subscribers data
subscribers = pd.read_csv("data/raw/subscribers.csv")

# Remove duplicate rows
subscribers = subscribers.drop_duplicates()

# Clean city names
city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "hyd": "Hyderabad",
    "calcutta": "Kolkata",
    "new delhi": "Delhi"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# Standardize auto-renew values
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)
# Clean age values
subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA
# Save cleaned subscribers data
subscribers.to_csv(
    "data/cleaned/subscribers_clean.csv",
    index=False
)

print("Subscribers data cleaned successfully!")
print("Cleaned rows:", len(subscribers))
print("City counts:")
print(subscribers["city"].value_counts())

# Load recharges data
recharges = pd.read_csv("data/raw/recharges.csv")

# Remove duplicate rows
recharges = recharges.drop_duplicates()

# Convert amount to numeric format
recharges["amount_inr"] = (
    recharges["amount_inr"]
    .astype(str)
    .str.replace(r"(?i)^INR\s*", "", regex=True)
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)
# Standardize status values
recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Save cleaned recharges data
recharges.to_csv(
    "data/cleaned/recharges_clean.csv",
    index=False
)

print("\nRecharges data cleaned successfully!")
print("Cleaned rows:", len(recharges))
print("\nStatus counts:")
print(recharges["status"].value_counts())

# Load tickets data
tickets = pd.read_csv("data/raw/tickets.csv")

# Remove duplicate rows
tickets = tickets.drop_duplicates()

# Clean text column
tickets["text"] = (
    tickets["text"]
    .astype(str)
    .str.strip()
)

# Standardize ticket categories
tickets["true_category"] = (
    tickets["true_category"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Save cleaned tickets data
tickets.to_csv(
    "data/cleaned/tickets_clean.csv",
    index=False
)

print("\nTickets data cleaned successfully!")
print("Cleaned rows:", len(tickets))
print("\nTicket category counts:")
print(tickets["true_category"].value_counts())
