
# import pandas as pd

# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_absolute_error
# from sklearn.metrics import mean_squared_error
# from sklearn.metrics import r2_score


# # 1. Load dataset
# df = pd.read_csv("data.csv")


# # 2. Select features
# features = [
#     "Age",
#     "Avg_Daily_Usage_Hours",
#     "Daily_Unlocks",
#     "Study_Hours",
#     "Physical_Activity_Hours",
#     "Sleep_Hours_Per_Night"
# ]

# X = df[features]
# y = df["Mental_Health_Score"]


# # 3. Handle missing values for this baseline exercise
# data = pd.concat([X, y], axis=1).dropna()

# X = data[features]
# y = data["Mental_Health_Score"]


# # 4. Split dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )


# # 5. Create Random Forest model
# model = RandomForestRegressor(
#     n_estimators=100,
#     max_depth=5,
#     random_state=42
# )


# # 6. Train model
# model.fit(X_train, y_train)


# # 7. Make predictions
# y_pred = model.predict(X_test)


# # 8. Evaluate model
# print("MAE:", mean_absolute_error(y_test, y_pred))

# print("MSE:", mean_squared_error(y_test, y_pred))

# print("R2 Score:", r2_score(y_test, y_pred))

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# 1. Load dataset
df = pd.read_csv("data.csv")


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

X = df[features]
y = df[target]


# 3. Handle missing values for this baseline exercise
data = pd.concat([X, y], axis=1).dropna()

X = data[features].apply(pd.to_numeric, errors="coerce")
y_num = pd.to_numeric(data[target], errors="coerce")


# 4-8. Split, create Random Forest model, train, predict, and evaluate
if y_num.notna().sum() == len(data):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))
else:
    y_cat = data[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
