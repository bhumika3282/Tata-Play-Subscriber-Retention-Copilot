
import pandas as pd

# Load test predictions and test customer data
predictions = pd.read_csv("outputs/test_scores.csv")
customers = pd.read_csv("data/cleaned/test.csv")

# Combine predictions with customer details
df = predictions.merge(
    customers[["subscriber_id", "monthly_recharge_inr"]],
    on="subscriber_id"
)

# Calculate expected revenue at risk
df["revenue_at_risk_inr"] = (
    df["churn_probability"] * df["monthly_recharge_inr"]
)

# Sort customers by highest revenue at risk
priority_list = df.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15)

# Select required columns
priority_list = priority_list[
    [
        "subscriber_id",
        "monthly_recharge_inr",
        "churn_probability",
        "revenue_at_risk_inr"
    ]
]

# Save priority list
priority_list.to_csv(
    "outputs/top_15_revenue_priority.csv",
    index=False
)

print("\nTOP 15 REVENUE AT RISK CUSTOMERS")
print(priority_list.round(2).to_string(index=False))

print("\nPriority list saved successfully!")
