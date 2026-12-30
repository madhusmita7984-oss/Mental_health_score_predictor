import pandas as pd
df=pd.read_csv("data.csv")

print(df.head()) #top 5 data show
print("Shape:",df.shape) #dataset size

print(df.info()) #column information
print(df.isnull().sum()) #missing values














#---------------

# Input features
X = df.drop("Mental_Health_Score", axis=1)

# Target variable
y = df["Mental_Health_Score"]

print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

#---------------

# Check all column data types
print(df.dtypes)

# Separate numerical columns
numeric_cols = df.select_dtypes(
    include=["int64", "float64"]
).columns

print("Numerical columns:", numeric_cols)

# Separate categorical columns
categorical_cols = df.select_dtypes(
    include=["object"]
).columns

print("Categorical columns:", categorical_cols)

#----------------
print(df.describe())

#--------------------
#This converts " Male " and "MALE" into "male".
df["Gender"] = (
    df["Gender"]
    .str.strip()
    .str.lower()
)

print(df["Gender"].value_counts())