
# import pandas as pd
# import numpy as np
# import joblib
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# # Load dataset
# df = pd.read_csv("data.csv")

# # Separate input and target
# X = df.drop(columns=["Stress_Level"])
# y = df["Stress_Level"]

# # Remove rows with missing target
# valid_rows = y.notna()

# X = X.loc[valid_rows]
# y = y.loc[valid_rows]

# # Split dataset using same settings as training
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )

# # Load trained model
# model = joblib.load("mental_health_model.joblib")

# # Make predictions
# predictions = model.predict(X_test)

# # Calculate errors
# absolute_errors = np.abs(y_test.values - predictions)

# # Create results table
# results = pd.DataFrame({
#     "Actual": y_test.values,
#     "Predicted": predictions,
#     "Absolute_Error": absolute_errors
# })

# print("\nPREDICTION RESULTS")
# print(results.head(10))

# print("\nMODEL ERROR ANALYSIS")

# mae = mean_absolute_error(y_test, predictions)

# rmse = np.sqrt(
#     mean_squared_error(y_test, predictions)
# )

# print("MAE:", mae)
# print("RMSE:", rmse)

# print("\nAverage Absolute Error:", absolute_errors.mean())

# # Plot actual vs predicted values
# plt.figure(figsize=(7, 5))

# plt.scatter(y_test, predictions)

# plt.xlabel("Actual Score")
# plt.ylabel("Predicted Score")
# plt.title("Actual vs Predicted Scores")

# plt.tight_layout()
# plt.show()

# # Plot prediction errors
# plt.figure(figsize=(7, 5))

# plt.hist(absolute_errors, bins=10)

# plt.xlabel("Absolute Error")
# plt.ylabel("Frequency")
# plt.title("Prediction Error Distribution")

# plt.tight_layout()
# plt.show()

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

# Separate input and target
target = "Stress_Level"
valid_rows = df[target].notna()
df = df.loc[valid_rows].copy()

numeric_cols = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Load trained model and match the exact input columns it expects
model = joblib.load("mental_health_model.joblib")
X = df[list(model.feature_names_in_)]

y_num = pd.to_numeric(df[target], errors="coerce")
is_regression = y_num.notna().sum() == len(df)

if is_regression:
    y = y_num
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    predictions = model.predict(X_test)
    absolute_errors = np.abs(y_test.values - predictions)

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions,
        "Absolute_Error": absolute_errors,
    })

    print("\nPREDICTION RESULTS")
    print(results.head(10))

    print("\nMODEL ERROR ANALYSIS")
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("\nAverage Absolute Error:", absolute_errors.mean())

    # Plot actual vs predicted values
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions)
    plt.xlabel("Actual Score")
    plt.ylabel("Predicted Score")
    plt.title("Actual vs Predicted Scores")
    plt.tight_layout()
    plt.show()

    # Plot prediction errors
    plt.figure(figsize=(7, 5))
    plt.hist(absolute_errors, bins=10)
    plt.xlabel("Absolute Error")
    plt.ylabel("Frequency")
    plt.title("Prediction Error Distribution")
    plt.tight_layout()
    plt.show()
else:
    y = df[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    predictions = model.predict(X_test)
    is_correct = y_test.values == predictions

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions,
        "Correct": is_correct,
    })

    print("\nPREDICTION RESULTS")
    print(results.head(10))

    print("\nMODEL ERROR ANALYSIS")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Misclassified:", int((~is_correct).sum()), "/", len(y_test))

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, predictions, labels=labels)

    # Plot confusion matrix
    plt.figure(figsize=(7, 5))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.xlabel("Predicted Stress Level")
    plt.ylabel("Actual Stress Level")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # Plot correct vs incorrect counts
    plt.figure(figsize=(7, 5))
    plt.bar(["Correct", "Incorrect"], [int(is_correct.sum()), int((~is_correct).sum())])
    plt.ylabel("Count")
    plt.title("Prediction Outcome Distribution")
    plt.tight_layout()
    plt.show()
