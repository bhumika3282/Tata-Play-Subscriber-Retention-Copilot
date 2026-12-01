
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import (
    preprocessor,
    numeric_features,
    categorical_features
)

# Load datasets
train = pd.read_csv("data/cleaned/train.csv")
validation = pd.read_csv("data/cleaned/validation.csv")

feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
y_train = train["churned"]

X_val = validation[feature_columns]
y_val = validation["churned"]

# Decision Tree
decision_tree = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

decision_tree.fit(X_train, y_train)

dt_train_pred = decision_tree.predict(X_train)
dt_val_pred = decision_tree.predict(X_val)

print("DECISION TREE")
print("Training Accuracy:", round(accuracy_score(y_train, dt_train_pred), 3))
print("Validation F1:", round(f1_score(y_val, dt_val_pred), 3))

# Random Forest
random_forest = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

random_forest.fit(X_train, y_train)

rf_train_pred = random_forest.predict(X_train)
rf_val_pred = random_forest.predict(X_val)

print("\nRANDOM FOREST")
print("Training Accuracy:", round(accuracy_score(y_train, rf_train_pred), 3))
print("Validation F1:", round(f1_score(y_val, rf_val_pred), 3))

print("\nTree models completed!")
