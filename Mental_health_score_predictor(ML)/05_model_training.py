
# # 1. Import libraries
# import pandas as pd
# from sklearn.impute import SimpleImputer
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_absolute_error
# from sklearn.metrics import mean_squared_error
# from sklearn.metrics import r2_score


# # 2. Load dataset
# df = pd.read_csv("data.csv")


# # 3. Select input features
# X = df[
#     [
#         "Age",
#         "Avg_Daily_Usage_Hours",
#         "Daily_Unlocks",
#         "Study_Hours",
#         "Physical_Activity_Hours",
#         "Sleep_Hours_Per_Night"
#     ]
# ]


# # 4. Select target
# y = df["Mental_Health_Score"]


# # 5. Remove rows with missing values in selected columns
# data = pd.concat([X, y], axis=1).dropna()

# X = data.drop("Mental_Health_Score", axis=1)
# y = data["Mental_Health_Score"]


# # 6. Split dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )


# # 7. Create model
# model = LinearRegression()


# # 8. Train model
# model.fit(X_train, y_train)


# # 9. Make predictions
# y_pred = model.predict(X_test)


# # 10. Evaluate model
# mae = mean_absolute_error(y_test, y_pred)
# mse = mean_squared_error(y_test, y_pred)
# r2 = r2_score(y_test, y_pred)


# print("Training Records:", len(X_train))
# print("Testing Records:", len(X_test))

# print("\nModel Performance")
# print("MAE:", mae)
# print("MSE:", mse)
# print("R2 Score:", r2)


# # 11. Compare actual and predicted values
# results = pd.DataFrame({
#     "Actual Score": y_test.values,
#     "Predicted Score": y_pred
# })

# print("\nPrediction Results:")
# print(results.head(10))













# import pandas as pd
# from sklearn.impute import SimpleImputer
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from sklearn.model_selection import train_test_split

# df = pd.read_csv("data.csv")

# features = [
#     "Age",
#     "Avg_Daily_Usage_Hours",
#     "Daily_Unlocks",
#     "Study_Hours",
#     "Physical_Activity_Hours",
#     "Sleep_Hours_Per_Night",
# ]
# target = "Mental_Health_Score"

# # Convert text numbers or bad strings (like "N/A") into NaN cleanly
# for col in features + [target]:
#     df[col] = pd.to_numeric(df[col], errors="coerce")

# # Drop only rows missing the target value
# df = df.dropna(subset=[target])

# X = df[features]
# y = df[target]

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Fill missing values in feature columns using training medians
# imputer = SimpleImputer(strategy="median")
# X_train = imputer.fit_transform(X_train)
# X_test = imputer.transform(X_test)

# model = LinearRegression()
# model.fit(X_train, y_train)
# y_pred = model.predict(X_test)

# print("Training Records:", len(X_train))
# print("Testing Records:", len(X_test))
# print("\nModel Performance")
# print("MAE:", mean_absolute_error(y_test, y_pred))
# print("MSE:", mean_squared_error(y_test, y_pred))
# print("R2 Score:", r2_score(y_test, y_pred))


"""import sys
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

print("Total rows loaded from data.csv:", len(df))
if len(df) == 0:
    print("data.csv has 0 data rows. Check that data.csv is not header-only.")
    sys.exit(1)

features = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
target = "Mental_Health_Score"

print("Raw target sample:", df[target].head(10).tolist())

# Extract leading numbers from strings like "7/10", "75%", or " 6.5 "
for col in features + [target]:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )

df = df.dropna(subset=[target])
print("Valid rows after target cleaning:", len(df))

if len(df) < 2:
    print("Not enough numeric target rows to split. Check the raw target sample above.")
    sys.exit(1)

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("\nModel Performance")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))"""


import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

features = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
target = "Stress_Level"

X = df[features].apply(pd.to_numeric, errors="coerce")
y_num = pd.to_numeric(df[target], errors="coerce")

if y_num.notna().sum() == len(df):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))
    print("\nModel Performance (Regression)")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))
else:
    y_cat = df[target].astype(str).str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))
    print("\nModel Performance (Classification)")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

