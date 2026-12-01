import pandas as pd
import joblib

from preprocessing import numeric_features, categorical_features

# Load selected Random Forest model
rf_model = joblib.load("outputs/best_random_forest_model.joblib")

# Get feature names after preprocessing
feature_names = rf_model.named_steps["preprocessor"].get_feature_names_out()

# Get feature importance values
importance_values = rf_model.named_steps["classifier"].feature_importances_

# Create dataframe
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\nTOP 5 FEATURES INFLUENCING CHURN")
print(importance_df.head(5))

# Save results
importance_df.to_csv("outputs/feature_importance.csv", index=False)

print("\nFeature importance saved successfully!")