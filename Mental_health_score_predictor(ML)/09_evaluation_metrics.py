
"""import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Select input features
features = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night"
]

X = df[features]
y = df["Mental_Health_Score"]

# 3. Handle missing values for this baseline
data = pd.concat([X, y], axis=1).dropna()
X = data[features]
y = data["Mental_Health_Score"]

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# 6. Train model
model.fit(X_train, y_train)

# 7. Predict
y_pred = model.predict(X_test)

# 8. Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# 9. Display results
print("MODEL EVALUATION")
print("-----------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)"""

import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# 1. Load dataset
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

# 2. Select input features and target
features = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]

target = (
    "Mental_Health_Score"
    if df["Mental_Health_Score"].notna().sum() > 0
    else "Stress_Level"
)
print("Target:", target)

X = df[features].apply(pd.to_numeric, errors="coerce")
y_num = pd.to_numeric(df[target], errors="coerce")
is_regression = y_num.notna().sum() == len(df)

imputer = SimpleImputer(
    strategy="median",
    add_indicator=True,
    keep_empty_features=True,
)

# 3-9. Split, train, predict, calculate metrics, and display results
if is_regression:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )
    model = make_pipeline(
        imputer,
        RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42,
        ),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("MODEL EVALUATION")
    print("-----------------------")
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)
else:
    y_cat = df[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    model = make_pipeline(
        imputer,
        RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
        ),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("MODEL EVALUATION")
    print("-----------------------")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

