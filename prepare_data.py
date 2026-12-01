
import pandas as pd
from sklearn.model_selection import train_test_split
from features import build_subscriber_features

# Load cleaned datasets
subscribers = pd.read_csv("data/cleaned/subscribers_clean.csv")
recharges = pd.read_csv("data/cleaned/recharges_clean.csv")

# Create recharge features
df = build_subscriber_features(subscribers, recharges)

# Target column
X = df.drop(columns=["churned"])
y = df["churned"]

# First split: 80% development data, 20% test data
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second split: 75% training, 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)

# Combine features and target
train = X_train.copy()
train["churned"] = y_train

validation = X_val.copy()
validation["churned"] = y_val

test = X_test.copy()
test["churned"] = y_test

# Save datasets
train.to_csv("data/cleaned/train.csv", index=False)
validation.to_csv("data/cleaned/validation.csv", index=False)
test.to_csv("data/cleaned/test.csv", index=False)

# Display results
print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Testing rows:", len(test))

print("\nChurners in each dataset:")
print("Train:", int(y_train.sum()))
print("Validation:", int(y_val.sum()))
print("Test:", int(y_test.sum()))

print("\nDatasets saved successfully!")
