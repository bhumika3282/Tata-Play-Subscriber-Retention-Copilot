
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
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

results = []

# Test tree depths from 1 to 10
for depth in range(1, 11):

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_predictions)
    val_f1 = f1_score(y_val, val_predictions)

    results.append({
        "Max Depth": depth,
        "Training Accuracy": round(train_accuracy, 3),
        "Validation F1": round(val_f1, 3)
    })

# Display comparison table
results_df = pd.DataFrame(results)

print("DECISION TREE DEPTH COMPARISON")
print(results_df.to_string(index=False))

best_row = results_df.loc[results_df["Validation F1"].idxmax()]

print("\nBest Tree Depth:", best_row["Max Depth"])
print("Best Validation F1:", best_row["Validation F1"])

print("\nTree depth comparison completed!")
