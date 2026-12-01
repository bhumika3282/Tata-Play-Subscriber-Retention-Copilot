
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import confusion_matrix

# Load validation data
validation = pd.read_csv("data/cleaned/validation.csv")

# Select features
from preprocessing import numeric_features, categorical_features

feature_columns = numeric_features + categorical_features

X_val = validation[feature_columns].copy()
y_val = validation["churned"]

X_val["auto_renew"] = X_val["auto_renew"].replace({
    "n": "No",
    "y": "Yes"
})

# Load saved models
lr_model = joblib.load("outputs/best_logistic_model.joblib")
rf_model = joblib.load("outputs/best_random_forest_model.joblib")

# Cost values
FN_COST = 1200
FP_COST = 300

# Thresholds from 0.10 to 0.90
thresholds = np.arange(0.10, 0.91, 0.05)

def calculate_cost(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    total_cost = (FN_COST * fn) + (FP_COST * fp)

    return {
        "Threshold": round(threshold, 2),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Total Cost": total_cost
    }

# Get churn probabilities
lr_probabilities = lr_model.predict_proba(X_val)[:, 1]
rf_probabilities = rf_model.predict_proba(X_val)[:, 1]

# Calculate Logistic Regression costs
lr_results = pd.DataFrame([
    calculate_cost(y_val, lr_probabilities, t)
    for t in thresholds
])

# Calculate Random Forest costs
rf_results = pd.DataFrame([
    calculate_cost(y_val, rf_probabilities, t)
    for t in thresholds
])

# Find cheapest threshold for each model
best_lr = lr_results.loc[lr_results["Total Cost"].idxmin()]
best_rf = rf_results.loc[rf_results["Total Cost"].idxmin()]

print("LOGISTIC REGRESSION THRESHOLD RESULTS")
print(lr_results.to_string(index=False))
print("\nBest Logistic Regression Threshold:")
print(best_lr.to_string())

print("\nRANDOM FOREST THRESHOLD RESULTS")
print(rf_results.to_string(index=False))
print("\nBest Random Forest Threshold:")
print(best_rf.to_string())

print("\nThreshold tuning completed!")
# Save threshold results
threshold_summary = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Best Threshold": best_lr["Threshold"],
        "Validation Cost": best_lr["Total Cost"]
    },
    {
        "Model": "Random Forest",
        "Best Threshold": best_rf["Threshold"],
        "Validation Cost": best_rf["Total Cost"]
    }
])

threshold_summary.to_csv(
    "outputs/best_thresholds.csv",
    index=False
)

print("\nBest thresholds saved successfully!")