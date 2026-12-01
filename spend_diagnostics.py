
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV, cross_val_score

# Load saved training data
X_train = pd.read_csv("outputs/spend_X_train.csv")
y_train = pd.read_csv("outputs/spend_y_train.csv").iloc[:, 0]

# 1. Linear Regression cross-validation R2
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

print("Linear Regression CV R2:", round(linear_scores.mean(), 3))

# 2. Tune Lasso and examine coefficients
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

lasso_search.fit(X_train, y_train)

lasso_coefficients = lasso_search.best_estimator_.named_steps["model"].coef_

coefficient_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": lasso_coefficients
})

print("\nLASSO COEFFICIENTS")
print(coefficient_df.to_string(index=False))

zero_features = coefficient_df[
    np.isclose(coefficient_df["Coefficient"], 0, atol=1e-8)
]["Feature"].tolist()

print("\nFeatures with zero coefficients:")
print(zero_features)

coefficient_df.to_csv(
    "outputs/lasso_coefficients.csv",
    index=False
)

# 3. Coefficient stability experiment
lr_coefficients = []
ridge_coefficients = []

feature_index = list(X_train.columns).index("hours_watched_per_week")

for k in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    lr_model.fit(X_sample, y_sample)

    lr_coefficients.append(
        lr_model.named_steps["model"].coef_[feature_index]
    )

    # Ridge with alpha 30
    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_model.fit(X_sample, y_sample)

    ridge_coefficients.append(
        ridge_model.named_steps["model"].coef_[feature_index]
    )

print("\nCOEFFICIENT STABILITY")
print("Linear Regression coefficients:", np.round(lr_coefficients, 4))
print("Ridge coefficients:", np.round(ridge_coefficients, 4))

lr_std = np.std(lr_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nPopulation Standard Deviation")
print("Linear Regression:", round(lr_std, 4))
print("Ridge:", round(ridge_std, 4))

print("\nSpend diagnostics completed!")
