import joblib

# # 1. Import libraries

# import pandas as pd

# from sklearn.model_selection import train_test_split
# from sklearn.pipeline import Pipeline
# from sklearn.compose import ColumnTransformer

# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import (
#     StandardScaler,
#     OneHotEncoder,
#     OrdinalEncoder
# )

# from sklearn.ensemble import RandomForestRegressor

# from sklearn.metrics import (
#     mean_absolute_error,
#     mean_squared_error,
#     r2_score
# )


# # 2. Load dataset

# df = pd.read_csv("data.csv")

# print("Dataset Shape:", df.shape)


# # 3. Define target and features

# target = "Mental_Health_Score"

# X = df.drop(columns=[target])
# y = df[target]


# # 4. Remove rows where target is missing

# valid_target = y.notna()

# X = X.loc[valid_target]
# y = y.loc[valid_target]


# # 5. Define feature columns

# numeric_cols = [
#     "Age",
#     "Avg_Daily_Usage_Hours",
#     "Daily_Unlocks",
#     "Study_Hours",
#     "Physical_Activity_Hours",
#     "Sleep_Hours_Per_Night"
# ]

# categorical_cols = [
#     "Gender",
#     "Country",
#     "Academic_Level",
#     "Most_Used_Platform",
#     "Purpose_Of_Use"
# ]

# ordinal_cols = ["Stress_Level"]


# # 6. Numerical preprocessing

# numeric_pipeline = Pipeline([
#     ("imputer", SimpleImputer(strategy="median")),
#     ("scaler", StandardScaler())
# ])


# # 7. Categorical preprocessing

# categorical_pipeline = Pipeline([
#     ("imputer", SimpleImputer(strategy="most_frequent")),
#     ("encoder", OneHotEncoder(handle_unknown="ignore"))
# ])


# # 8. Ordinal preprocessing

# stress_order = [[
#     "Low",
#     "Medium",
#     "High",
#     "Very High"
# ]]

# ordinal_pipeline = Pipeline([
#     ("imputer", SimpleImputer(strategy="most_frequent")),
#     ("encoder", OrdinalEncoder(
#         categories=stress_order,
#         handle_unknown="use_encoded_value",
#         unknown_value=-1
#     ))
# ])


# # 9. Combine preprocessing

# preprocessor = ColumnTransformer([
#     ("numeric", numeric_pipeline, numeric_cols),
#     ("categorical", categorical_pipeline, categorical_cols),
#     ("ordinal", ordinal_pipeline, ordinal_cols)
# ])


# # 10. Create complete ML pipeline

# model_pipeline = Pipeline([
#     ("preprocessor", preprocessor),

#     ("model", RandomForestRegressor(
#         n_estimators=100,
#         max_depth=5,
#         random_state=42
#     ))
# ])


# # 11. Split dataset

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )


# # 12. Train complete pipeline

# model_pipeline.fit(X_train, y_train)


# # 13. Make predictions

# predictions = model_pipeline.predict(X_test)


# # 14. Evaluate model

# print("\nMODEL PERFORMANCE")

# print("MAE:",
#       mean_absolute_error(y_test, predictions))

# print("MSE:",
#       mean_squared_error(y_test, predictions))

# print("RMSE:",
#       mean_squared_error(y_test, predictions) ** 0.5)

# print("R2 Score:",
#       r2_score(y_test, predictions))


# # 15. Show predictions

# results = pd.DataFrame({
#     "Actual Score": y_test.values,
#     "Predicted Score": predictions
# })

# print("\nPrediction Results:")
# print(results.head(10))


#import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

target = (
    "Mental_Health_Score"
    if df["Mental_Health_Score"].notna().sum() > 0
    else "Stress_Level"
)
df = df.loc[df[target].notna()].copy()

numeric_cols = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
categorical_cols = [
    "Gender",
    "Country",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
]
ordinal_cols = [] if target == "Stress_Level" else ["Stress_Level"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

X = df[numeric_cols + categorical_cols + ordinal_cols]
y_num = pd.to_numeric(df[target], errors="coerce")
is_regression = y_num.notna().sum() == len(df)

transformers = [
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]),
        numeric_cols,
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]),
        categorical_cols,
    ),
]

if ordinal_cols:
    transformers.append((
        "ordinal",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["Low", "Medium", "High", "Very High"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]),
        ordinal_cols,
    ))

preprocessor = ColumnTransformer(transformers)

if is_regression:
    y = y_num
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    estimator = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
else:
    y = df[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    estimator = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", estimator),
])

model_pipeline.fit(X_train, y_train)
joblib.dump(model_pipeline, "mental_health_model.joblib")
print("Saved mental_health_model.joblib for target:", target)
