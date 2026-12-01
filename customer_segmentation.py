# churn_rates = df.groupby("segment")["churned"].mean() * 100
# profile["churn_rate"] = profile["segment"].map(churn_rates)
# profile["churn_rate"] = profile["segment"].map(churn_rates)
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load cleaned subscriber data
df = pd.read_csv("data/cleaned/subscribers_clean.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means with K=3
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["segment"] = kmeans.fit_predict(X_scaled)

# Save customer-level segment assignments
df.to_csv(
    "outputs/customer_segments.csv",
    index=False
)


# Generate segment profiles
profile = df.groupby("segment")[features].mean().round(2)

# Add customer count
profile["customer_count"] = df.groupby("segment").size()

# Add churn rate
profile["churn_rate"] = (
    df.groupby("segment")["churned"].mean() * 100
).round(2)

# Convert segment index into a column
profile = profile.reset_index()

# Identify Premium and At-Risk segments
premium_segment = profile.loc[
    profile["monthly_recharge_inr"].idxmax(), "segment"
]

at_risk_segment = profile.loc[
    profile["churn_rate"].idxmax(), "segment"
]

# Assign business-friendly names
def assign_segment_name(segment):
    if segment == premium_segment:
        return "Premium"
    elif segment == at_risk_segment:
        return "At-Risk"
    else:
        return "Regular"

profile["segment_name"] = profile["segment"].apply(
    assign_segment_name
)

print("\nUPDATED CUSTOMER SEGMENT PROFILES")
print(profile.to_string(index=False))

# Save profiles
profile.to_csv("outputs/segment_profiles.csv", index=False)

# Save required customer segment assignments
segment_names = dict(
    zip(profile["segment"], profile["segment_name"])
)

segments = df[["subscriber_id", "segment"]].copy()
segments["segment_name"] = segments["segment"].map(segment_names)

segments = segments.rename(columns={"segment": "segment_id"})

segments.to_csv("outputs/segments.csv", index=False)

print("\nCustomer segments saved successfully!")
print("Total customers:", len(df))
print("Number of segments:", df["segment"].nunique())

# Assign a new subscriber to the nearest cluster
new_subscriber = [[4, 15, 520]]

# Scale using the existing fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate distances to all cluster centroids
distances = kmeans.transform(new_scaled)[0]

print("\nNEW SUBSCRIBER CLUSTER DISTANCES")
for i, distance in enumerate(distances):
    print(f"Segment {i}: {distance:.4f}")

# Predict nearest cluster
predicted_segment = kmeans.predict(new_scaled)[0]

predicted_name = profile.loc[
    profile["segment"] == predicted_segment,
    "segment_name"
].iloc[0]

print("\nPredicted Segment:", predicted_segment)
print("Segment Name:", predicted_name)
print("Nearest distance:", distances[predicted_segment])
