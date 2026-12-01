
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score

# Load subscriber data
df = pd.read_csv("data/cleaned/subscribers_clean.csv")

# Keep only non-churned customers
df = df[df["churned"] == 0].copy()

# Select input features and target
features = [
    "tenure_months",
    "age",
    "add_on_count",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = df[features]
y = df["monthly_recharge_inr"]

print("Non-churned customers:", len(df))
print("Input features:", features)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Preprocessing
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Cross-validation setup
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Alpha values to test
alphas = [0.01, 0.1, 1, 10, 100]

# Ridge Regression
ridge_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alphas},
    scoring="neg_mean_absolute_error",
    cv=cv
)

ridge_search.fit(X_train, y_train)

# Lasso Regression
lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alphas},
    scoring="neg_mean_absolute_error",
    cv=cv
)

lasso_search.fit(X_train, y_train)

# Evaluate both models
results = []

for name, search in [
    ("Ridge", ridge_search),
    ("Lasso", lasso_search)
]:
    predictions = search.predict(X_test)

    cv_mae = -search.best_score_
    test_mae = mean_absolute_error(y_test, predictions)
    test_r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "Best Alpha": search.best_params_["model__alpha"],
        "CV MAE": cv_mae,
        "Test MAE": test_mae,
        "Test R2": test_r2
    })

    print(f"\n{name} Regression Results")
    print("Best Alpha:", search.best_params_["model__alpha"])
    print("Cross-validation MAE:", round(cv_mae, 3))
    print("Test MAE:", round(test_mae, 3))
    print("Test R2:", round(test_r2, 3))

# Compare models
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/spend_regression_results.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df.round(3))

print("\nSpend regression completed successfully!")
