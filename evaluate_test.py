import pandas as pd
import joblib

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("UPDATED EVALUATION STARTED")

test = pd.read_csv("data/cleaned/test.csv")

from preprocessing import numeric_features, categorical_features

feature_columns = numeric_features + categorical_features

X_test = test[feature_columns].copy()
y_test = test["churned"]

X_test["auto_renew"] = X_test["auto_renew"].replace({
    "n": "No",
    "y": "Yes"
})

lr_model = joblib.load("outputs/best_logistic_model.joblib")
rf_model = joblib.load("outputs/best_random_forest_model.joblib")

thresholds = {
    "Logistic Regression": 0.20,
    "Random Forest": 0.30
}

models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model
}

FN_COST = 1200
FP_COST = 300

for name, model in models.items():

    print("\nCURRENT MODEL:", name)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= thresholds[name]).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    print("Threshold:", thresholds[name])
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 3))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 3))
    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 3))
    print("Total Cost: ₹", total_cost)

print("\nTEST EVALUATION COMPLETED!")
# Generate final test predictions using Random Forest
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

rf_predictions = (rf_probabilities >= 0.20).astype(int)

# Create test scores dataframe
test_scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"],
    "churn_probability": rf_probabilities,
    "churned": rf_predictions
})

# Save predictions
test_scores.to_csv("outputs/test_scores.csv", index=False)

print("\nTest scores saved successfully!")
print("Total test predictions:", len(test_scores))
print(test_scores.head())