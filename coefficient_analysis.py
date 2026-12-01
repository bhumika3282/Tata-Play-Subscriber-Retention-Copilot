
import pandas as pd

# Load cleaned subscriber data
df = pd.read_csv("data/cleaned/subscribers_clean.csv")

# Select five required features
features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "churned"
]

# Correlation matrix for the four viewing features
viewing_features = features[:4]
correlation = df[viewing_features].corr()

print("\nCOLLINEARITY CORRELATION MATRIX")
print(correlation.round(3))

# Find pairs with absolute correlation above 0.9
print("\nHIGHLY CORRELATED FEATURE PAIRS")

for i in range(len(viewing_features)):
    for j in range(i + 1, len(viewing_features)):
        value = correlation.iloc[i, j]

        if abs(value) > 0.9:
            print(
                viewing_features[i],
                "<->",
                viewing_features[j],
                ":",
                round(value, 3)
            )

# Save correlation matrix
correlation.to_csv("outputs/collinearity_matrix.csv")

print("\nCollinearity analysis completed successfully!")
