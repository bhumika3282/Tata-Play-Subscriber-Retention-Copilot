
import pandas as pd

# Load cleaned subscriber data
df = pd.read_csv("data/cleaned/subscribers_clean.csv")

print("Dataset shape:", df.shape)

# Select revenue and customer behaviour features
features = [
    "tenure_months",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "support_calls_90d",
    "churned"
]

print("\nSelected columns:")
print(df[features].head())

# Correlation analysis
correlation = df[features].corr()

print("\nCORRELATION MATRIX")
print(correlation.round(3))

# Save correlation results
correlation.to_csv("outputs/correlation_matrix.csv")

print("\nCorrelation analysis saved successfully!")
