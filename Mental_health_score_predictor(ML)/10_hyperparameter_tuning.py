"""
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Select features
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

# 3. Remove missing rows for baseline
data = pd.concat([X, y], axis=1).dropna()
X = data[features]
y = data["Mental_Health_Score"]

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create model
model = RandomForestRegressor(random_state=42)

# 6. Define parameter combinations
params = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [3, 5, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# 7. Start hyperparameter tuning
search = RandomizedSearchCV(
    estimator=model,
    param_distributions=params,
    n_iter=10,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1
)

# 8. Train and search
search.fit(X_train, y_train)

# 9. Get best model
best_model = search.best_estimator_

print("Best Parameters:")
print(search.best_params_)

print("Best CV MAE:")
print(-search.best_score_)

# 10. Final test evaluation
predictions = best_model.predict(X_test)

print("Test MAE:",
      mean_absolute_error(y_test, predictions))

print("Test R2:",
      r2_score(y_test, predictions))""" 

import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

# 1. Load dataset
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

# 2. Select features and target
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

# 3. Convert features cleanly without dropping rows
X = df[features].apply(pd.to_numeric, errors="coerce")
y_num = pd.to_numeric(df[target], errors="coerce")
is_regression = y_num.notna().sum() == len(df)

imputer = SimpleImputer(
    strategy="median",
    add_indicator=True,
    keep_empty_features=True,
)

# 4-6. Split data, build Pipeline, and define parameter combinations
params = {
    "model__n_estimators": (50, 100, 150, 200),
    "model__max_depth": (3, 5, 8, 10, None),
    "model__min_samples_split": (2, 5, 10),
    "model__min_samples_leaf": (1, 2, 4),
}

if is_regression:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )
    pipe = Pipeline([
        ("imputer", imputer),
        ("model", RandomForestRegressor(random_state=42)),
    ])
    scoring = "neg_mean_absolute_error"
else:
    y_cat = df[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    pipe = Pipeline([
        ("imputer", imputer),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    scoring = "accuracy"

# 7. Start hyperparameter tuning
search = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=params,
    n_iter=10,
    cv=5,
    scoring=scoring,
    random_state=42,
    n_jobs=-1,
)

# 8. Train and search
search.fit(X_train, y_train)

# 9. Get best model
best_model = search.best_estimator_

print("Best Parameters:")
print(search.best_params_)

# 10. Final test evaluation
predictions = best_model.predict(X_test)

if is_regression:
    print("Best CV MAE:")
    print(-search.best_score_)
    print("Test MAE:", mean_absolute_error(y_test, predictions))
    print("Test R2:", r2_score(y_test, predictions))
else:
    print("Best CV Accuracy:")
    print(search.best_score_)
    print("Test Accuracy:", accuracy_score(y_test, predictions))
