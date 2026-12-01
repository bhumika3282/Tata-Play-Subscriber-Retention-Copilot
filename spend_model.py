
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load cleaned data
df = pd.read_csv("data/cleaned/subscribers_clean.csv")

# Use only non-churned subscribers
df = df[df["churned"] == 0].copy()

# Seven input features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = df[features]
y = df["next_cycle_recharge_inr"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Alpha values for tuning
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Model pipelines
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Tune Ridge
ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)
ridge_search.fit(X_train, y_train)

# Tune Lasso
lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)
lasso_search.fit(X_train, y_train)
# Check Lasso coefficients
lasso_model = lasso_search.best_estimator_.named_steps["model"]

print("\nLASSO COEFFICIENTS")
for feature, coefficient in zip(features, lasso_model.coef_):
    print(feature, ":", round(coefficient, 8))

print("\nFEATURES WITH ZERO COEFFICIENTS")
for feature, coefficient in zip(features, lasso_model.coef_):
    if coefficient == 0:
        print(feature)

# Linear Regression
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
linear_pipeline.fit(X_train, y_train)

# Evaluate models
models = [
    ("Linear Regression", linear_pipeline, None, None),
    ("Ridge", ridge_search.best_estimator_,
     ridge_search.best_params_["model__alpha"],
     ridge_search.best_score_),
    ("Lasso", lasso_search.best_estimator_,
     lasso_search.best_params_["model__alpha"],
     lasso_search.best_score_)
]

results = []

for name, model, alpha, cv_r2 in models:
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Best Alpha": alpha,
        "CV R2": cv_r2,
        "Test R2": r2_score(y_test, predictions),
        "Test MAE": mean_absolute_error(y_test, predictions),
        "Test RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    })

results_df = pd.DataFrame(results)

print("\nSPEND MODEL COMPARISON")
print(results_df.round(3).to_string(index=False))

# Save results
results_df.to_csv(
    "outputs/spend_model_comparison.csv",
    index=False
)

# Save best Ridge model for revenue-risk analysis
import joblib
joblib.dump(
    ridge_search.best_estimator_,
    "outputs/best_spend_ridge.joblib"
)

# Save training and test data for the stability experiment
X_train.to_csv("outputs/spend_X_train.csv", index=False)
y_train.to_csv("outputs/spend_y_train.csv", index=False)

print("\nBest Ridge Alpha:", ridge_search.best_params_)
print("Best Lasso Alpha:", lasso_search.best_params_)
print("\nSpend regression completed successfully!")
# Lasso zero coefficient verification
lasso_model = lasso_search.best_estimator_.named_steps["model"]

print("\nLASSO COEFFICIENTS")
for feature, coefficient in zip(features, lasso_model.coef_):
    print(f"{feature}: {coefficient:.8f}")

print("\nFEATURES WITH ZERO COEFFICIENTS")
for feature, coefficient in zip(features, lasso_model.coef_):
    if np.isclose(coefficient, 0, atol=1e-8):
        print(feature)