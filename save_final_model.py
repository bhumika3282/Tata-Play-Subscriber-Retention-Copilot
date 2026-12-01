import pandas as pd
import numpy as np
import joblib
import os

from preprocessing import numeric_features, categorical_features

os.makedirs("outputs", exist_ok=True)

# Load the tuned Random Forest model
selected_model = joblib.load(
    "outputs/best_random_forest_model.joblib"
)

# Save the final selected model
joblib.dump(selected_model, "outputs/churn_model.joblib")

print("Final Random Forest model saved successfully!")

# Reload the saved model
loaded_model = joblib.load("outputs/churn_model.joblib")

# Load test data
test = pd.read_csv("data/cleaned/test.csv")

feature_columns = numeric_features + categorical_features
X_test = test[feature_columns].copy()

X_test["auto_renew"] = X_test["auto_renew"].replace({
    "n": "No",
    "y": "Yes"
})

# Compare predictions before and after saving
original_predictions = selected_model.predict_proba(X_test)[:, 1]
reloaded_predictions = loaded_model.predict_proba(X_test)[:, 1]

print(
    "Predictions identical after reload:",
    np.array_equal(original_predictions, reloaded_predictions)
)

print("Final model path: outputs/churn_model.joblib")