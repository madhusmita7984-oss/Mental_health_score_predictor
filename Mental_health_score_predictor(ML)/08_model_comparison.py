
# import pandas as pd

# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.ensemble import RandomForestRegressor

# from sklearn.metrics import mean_absolute_error, r2_score


# # Load dataset
# df = pd.read_csv("data.csv")


# # Select numerical features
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


# # Remove missing rows for baseline comparison
# data = pd.concat([X, y], axis=1).dropna()

# X = data[features]
# y = data["Mental_Health_Score"]


# # Split data once for fair comparison
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )


# # Create models
# models = {
#     "Linear Regression": LinearRegression(),

#     "Decision Tree": DecisionTreeRegressor(
#         max_depth=5, random_state=42
#     ),

#     "Random Forest": RandomForestRegressor(
#         n_estimators=100,
#         max_depth=5,
#         random_state=42
#     )
# }


# # Train and evaluate
# results = []

# for name, model in models.items():

#     model.fit(X_train, y_train)

#     predictions = model.predict(X_test)

#     mae = mean_absolute_error(y_test, predictions)
#     r2 = r2_score(y_test, predictions)

#     results.append({
#         "Model": name,
#         "MAE": mae,
#         "R2 Score": r2
#     })


# # Display comparison
# result_df = pd.DataFrame(results)

# print("\nMODEL COMPARISON")
# print(result_df.to_string(index=False))
















"""import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score


# Load dataset
df = pd.read_csv("data.csv")


# Select numerical features and target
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


# Remove missing rows for baseline comparison
data = pd.concat([X, y], axis=1).dropna()

X = data[features].apply(pd.to_numeric, errors="coerce")
y_num = pd.to_numeric(data[target], errors="coerce")
is_regression = y_num.notna().sum() == len(data)


# Split data once for fair comparison
if is_regression:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42,
        ),
    }
else:
    y_cat = data[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
        ),
    }


# Train and evaluate
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    if is_regression:
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "R2 Score": r2_score(y_test, predictions),
        })
    else:
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
        })


# Display comparison
result_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(result_df.to_string(index=False))"""

import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


# Load dataset
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()


# Select numerical features and target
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


def build_imputer():
    return SimpleImputer(
        strategy="median",
        add_indicator=True,
        keep_empty_features=True,
    )


# Split data once for fair comparison
if is_regression:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )
    models = {
        "Linear Regression": make_pipeline(
            build_imputer(),
            LinearRegression(),
        ),
        "Decision Tree": make_pipeline(
            build_imputer(),
            DecisionTreeRegressor(max_depth=5, random_state=42),
        ),
        "Random Forest": make_pipeline(
            build_imputer(),
            RandomForestRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=42,
            ),
        ),
    }
else:
    y_cat = df[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    models = {
        "Logistic Regression": make_pipeline(
            build_imputer(),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        "Decision Tree": make_pipeline(
            build_imputer(),
            DecisionTreeClassifier(max_depth=5, random_state=42),
        ),
        "Random Forest": make_pipeline(
            build_imputer(),
            RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42,
            ),
        ),
    }


# Train and evaluate
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    if is_regression:
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "R2 Score": r2_score(y_test, predictions),
        })
    else:
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
        })


# Display comparison
result_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(result_df.to_string(index=False))

