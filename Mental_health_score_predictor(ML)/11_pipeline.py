import joblib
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
