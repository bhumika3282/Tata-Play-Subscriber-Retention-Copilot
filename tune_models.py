
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from preprocessing import (
    preprocessor,
    numeric_features,
    categorical_features
)

# Load training data only
train = pd.read_csv("data/cleaned/train.csv")

feature_columns = numeric_features + categorical_features
X_train = train[feature_columns].copy()
y_train = train["churned"]

X_train["auto_renew"] = X_train["auto_renew"].replace({
    "n": "No",
    "y": "Yes"
})
# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# --------------------------------
# 1. Logistic Regression tuning
# --------------------------------

lr_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("Tuning Logistic Regression...")
lr_search.fit(X_train, y_train)
print("\nLOGISTIC REGRESSION RESULTS")
print("Best Parameters:", lr_search.best_params_)
print("Best CV F1:", round(lr_search.best_score_, 3))
print("CV F1 Standard Deviation:", round(
    lr_search.cv_results_["std_test_score"][lr_search.best_index_], 3
))
print("\nBest Logistic Regression Parameters:", lr_search.best_params_)
print("Best Logistic Regression CV F1:", round(lr_search.best_score_, 3))
print("Logistic Regression CV Standard Deviation:", round(lr_search.cv_results_["std_test_score"][lr_search.best_index_], 3))

print("\nLOGISTIC REGRESSION RESULTS")
print("Best Parameters:", lr_search.best_params_)
print("Best CV F1:", round(lr_search.best_score_, 3))

lr_std = lr_search.cv_results_["std_test_score"][
    lr_search.best_index_
]
print("CV F1 Standard Deviation:", round(lr_std, 3))


# --------------------------------
# 2. Random Forest tuning
# --------------------------------

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

rf_parameters = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nTuning Random Forest...")
rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST RESULTS")
print("Best Parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))

rf_std = rf_search.cv_results_["std_test_score"][
    rf_search.best_index_
]
print("CV F1 Standard Deviation:", round(rf_std, 3))

print("\nHyperparameter tuning completed!")
import joblib

joblib.dump(lr_search.best_estimator_, "outputs/best_logistic_model.joblib")
joblib.dump(rf_search.best_estimator_, "outputs/best_random_forest_model.joblib")

print("\nBest models saved successfully!")