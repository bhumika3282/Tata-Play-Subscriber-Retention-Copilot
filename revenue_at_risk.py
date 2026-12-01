
import pandas as pd
import numpy as np
import joblib

# Load test data
test = pd.read_csv("data/cleaned/test.csv")

# Load churn probabilities
scores = pd.read_csv("outputs/test_scores.csv")

# Load segment assignments
segments = pd.read_csv("outputs/segments.csv")

# Load best Ridge spend model
spend_model = joblib.load("outputs/best_spend_ridge.joblib")

# Seven features used by the spend model
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Predict next-cycle recharge for all 480 test subscribers
predicted_recharge = spend_model.predict(test[features])

predictions = pd.DataFrame({
    "subscriber_id": test["subscriber_id"],
    "predicted_next_recharge_inr": predicted_recharge
})

# Combine churn probabilities and actual churn labels
result = scores.merge(
    predictions,
    on="subscriber_id",
    how="inner"
)

# Add segment names
result = result.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Calculate revenue at risk
result["revenue_at_risk_inr"] = (
    result["churn_probability"] *
    result["predicted_next_recharge_inr"]
)

# Select top 15 subscribers
priority = result.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Arrange required columns
priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save final output
priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority.to_string(index=False))

print("\nTotal Revenue at Risk:")
print(round(priority["revenue_at_risk_inr"].sum(), 2))

print("\nActually Churned Subscribers in Top 15:")
print(priority["churned"].sum())

print("\nRetention priority file saved successfully!")
