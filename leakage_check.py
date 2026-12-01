
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Load datasets
train = pd.read_csv("data/cleaned/train.csv")
validation = pd.read_csv("data/cleaned/validation.csv")

# Target
y_train = train["churned"]
y_val = validation["churned"]

# Feature columns
numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

# Normalize auto-renew values
for df in [train, validation]:
    df["auto_renew"] = df["auto_renew"].replace({
        "n": "No", "y": "Yes"
    })

# Preprocessing function
def build_model(numeric_cols, categorical_cols):
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

# Experiment 1: Without leakage columns
X_train_clean = train[numeric_features + categorical_features]
X_val_clean = validation[numeric_features + categorical_features]

clean_model = build_model(numeric_features, categorical_features)
clean_model.fit(X_train_clean, y_train)
clean_predictions = clean_model.predict(X_val_clean)

# Experiment 2: With leakage columns
leaky_numeric = numeric_features + ["next_cycle_recharge_inr"]
leaky_categorical = categorical_features + ["closure_request_logged"]

X_train_leaky = train[leaky_numeric + leaky_categorical]
X_val_leaky = validation[leaky_numeric + leaky_categorical]

leaky_model = build_model(leaky_numeric, leaky_categorical)
leaky_model.fit(X_train_leaky, y_train)
leaky_predictions = leaky_model.predict(X_val_leaky)

# Display comparison
print("\nLEAKAGE EXPERIMENT RESULTS")

print("\nWITHOUT LEAKAGE:")
print("Accuracy:", round(accuracy_score(y_val, clean_predictions), 3))
print("F1 Score:", round(f1_score(y_val, clean_predictions), 3))

print("\nWITH LEAKAGE:")
print("Accuracy:", round(accuracy_score(y_val, leaky_predictions), 3))
print("F1 Score:", round(f1_score(y_val, leaky_predictions), 3))

print("\nLeakage experiment completed!")
