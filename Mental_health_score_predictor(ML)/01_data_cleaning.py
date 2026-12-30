
#Step 1: Load and inspect the data
import pandas as pd
import numpy as np

df = pd.read_csv("data.csv")

print("Original shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nData types:")
print(df.dtypes)

#Step 2: Check missing values percentage

missing_percentage = (
    df.isnull().sum() / len(df)
) * 100

print(missing_percentage.sort_values(ascending=False))

#Step 3: Check duplicate records
print("Before:", df.shape)

df = df.drop_duplicates()

print("After:", df.shape)

#Step 4: Check numerical values
numeric_columns = df.select_dtypes(
    include=np.number
).columns

for col in numeric_columns:
    print("\nColumn:", col)
    print("Minimum:", df[col].min())
    print("Maximum:", df[col].max())

#Step 5: Check categorical values
categorical_columns = df.select_dtypes(
    include="object"
).columns

for col in categorical_columns:
    print("\n", col)
    print(df[col].value_counts(dropna=False))

    