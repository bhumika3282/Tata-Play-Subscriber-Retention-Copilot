
import pandas as pd
import os
import shutil

# Create required output folders
os.makedirs("data/clean", exist_ok=True)
os.makedirs("data/cleaned", exist_ok=True)

# -------------------------
# 1. CLEAN SUBSCRIBERS
# -------------------------

subscribers = pd.read_csv("data/raw/subscribers.csv")
subscribers = subscribers.drop_duplicates().copy()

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
    subscribers["city"].astype(str)
    .str.strip().str.lower()
    .replace(city_mapping)
    .str.title()
)

subscribers["auto_renew"] = (
    subscribers["auto_renew"].astype(str)
    .str.strip().str.lower()
    .replace({
        "yes": "Yes", "y": "Yes",
        "no": "No", "n": "No"
    })
)

subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

# Save required and compatibility outputs
subscribers.to_csv("data/clean/subscribers.csv", index=False)
subscribers.to_csv("data/cleaned/subscribers_clean.csv", index=False)

print("Subscribers cleaned:", len(subscribers))
print(subscribers["city"].value_counts())
print("Auto renew:", subscribers["auto_renew"].value_counts().to_dict())
print("Missing age:", subscribers["age"].isna().sum())

# -------------------------
# 2. CLEAN RECHARGES
# -------------------------

recharges = pd.read_csv("data/raw/recharges.csv")
recharges = recharges.drop_duplicates().copy()

# Remove recharge rows with unknown subscriber IDs
valid_subscriber_ids = set(subscribers["subscriber_id"])
recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

# Build subscriber monthly recharge lookup
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Identify non-plain numeric amounts
amount_text = recharges["amount_inr"].astype(str).str.strip()

malformed = ~amount_text.str.fullmatch(
    r"\d+(?:\.\d+)?"
)

# Rebuild malformed amounts using subscriber monthly recharge
recharges["amount_inr"] = recharges["amount_inr"].astype(object)

recharges.loc[malformed, "amount_inr"] = (
    recharges.loc[malformed, "subscriber_id"]
    .map(monthly_amounts)
)
# Convert all amounts to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Standardize status
recharges["status"] = (
    recharges["status"].astype(str)
    .str.strip().str.lower()
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
).dt.strftime("%Y-%m-%d")

# Save required and compatibility outputs
recharges.to_csv("data/clean/recharges.csv", index=False)
recharges.to_csv("data/cleaned/recharges_clean.csv", index=False)

print("\nRecharges cleaned:", len(recharges))
print("Status counts:")
print(recharges["status"].value_counts())
print("Successful recharge total:",
      recharges.loc[
          recharges["status"] == "success", "amount_inr"
      ].sum())

# -------------------------
# 3. COPY PLANS UNCHANGED
# -------------------------

shutil.copy2(
    "data/raw/plans.csv",
    "data/clean/plans.csv"
)

# -------------------------
# 4. CLEAN TICKETS FOR PART D
# -------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets.drop_duplicates().copy()

tickets["text"] = tickets["text"].astype(str).str.strip()
tickets["true_category"] = (
    tickets["true_category"].astype(str)
    .str.strip().str.lower()
)

tickets.to_csv(
    "data/cleaned/tickets_clean.csv",
    index=False
)

print("\nTickets cleaned:", len(tickets))
print("\nAll cleaning steps completed successfully.")
