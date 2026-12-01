
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Load datasets
train = pd.read_csv("data/cleaned/train.csv")
validation = pd.read_csv("data/cleaned/validation.csv")
test = pd.read_csv("data/cleaned/test.csv")

# Standardize auto_renew values
for df in [train, validation, test]:
    df["auto_renew"] = df["auto_renew"].replace({
        "n": "No",
        "y": "Yes"
    })

# Numerical features
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

# Categorical features
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing methods
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    sparse_threshold=0
)

# Separate features and target
X_train = train[numeric_features + categorical_features]
X_val = validation[numeric_features + categorical_features]
X_test = test[numeric_features + categorical_features]

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Display results
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)

print("\nTotal processed features:",
      len(preprocessor.get_feature_names_out()))

print("Learned median age:",
      preprocessor.named_transformers_["num"]
      .named_steps["imputer"].statistics_[1])

print("Training mean tenure:",
      round(preprocessor.named_transformers_["num"]
      .named_steps["scaler"].mean_[0], 2))

print("Missing values after preprocessing:",
      np.isnan(X_train_processed).sum())

print("\nPreprocessing completed successfully!")
