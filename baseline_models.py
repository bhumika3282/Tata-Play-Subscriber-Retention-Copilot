
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.pipeline import Pipeline

# Import preprocessing setup
from preprocessing import (
    preprocessor,
    numeric_features,
    categorical_features
)

# Load training and validation datasets
train = pd.read_csv("data/cleaned/train.csv")
validation = pd.read_csv("data/cleaned/validation.csv")

# Select input features
feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
y_train = train["churned"]

X_val = validation[feature_columns]
y_val = validation["churned"]

# --------------------------------
# MODEL 1: Majority Class Baseline
# --------------------------------

# Always predict 0 (not churned)
baseline_predictions = [0] * len(y_val)

print("MAJORITY CLASS BASELINE")
print("Accuracy:", round(accuracy_score(y_val, baseline_predictions), 3))
print("Precision:", round(precision_score(y_val, baseline_predictions, zero_division=0), 3))
print("Recall:", round(recall_score(y_val, baseline_predictions, zero_division=0), 3))
print("F1 Score:", round(f1_score(y_val, baseline_predictions, zero_division=0), 3))


# --------------------------------
# MODEL 2: Logistic Regression
# --------------------------------

logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
logistic_model.fit(X_train, y_train)

# Predict validation data
logistic_predictions = logistic_model.predict(X_val)

# Display metrics
print("\nLOGISTIC REGRESSION")
print("Accuracy:", round(accuracy_score(y_val, logistic_predictions), 3))
print("Precision:", round(precision_score(y_val, logistic_predictions, zero_division=0), 3))
print("Recall:", round(recall_score(y_val, logistic_predictions, zero_division=0), 3))
print("F1 Score:", round(f1_score(y_val, logistic_predictions, zero_division=0), 3))

print("\nBaseline and Logistic Regression completed!")
