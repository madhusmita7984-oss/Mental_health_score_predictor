
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load the trained ML pipeline
model_pipeline = joblib.load("mental_health_model.joblib")

# Get preprocessing component
preprocessor = model_pipeline.named_steps["preprocessor"]

# Get trained Random Forest model
random_forest = model_pipeline.named_steps["model"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get importance values
importance_values = random_forest.feature_importances_

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort from highest to lowest
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

# Display top 15 features
top_features = importance_df.head(15)

# Plot feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()
