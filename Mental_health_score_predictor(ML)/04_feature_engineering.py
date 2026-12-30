
import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("data.csv")

print("Original Dataset:")
print(df.head())

print("\nOriginal Shape:", df.shape)


# 2. Create Total Tracked Hours
df["Total_Tracked_Hours"] = (
    df["Study_Hours"]
    + df["Physical_Activity_Hours"]
    + df["Avg_Daily_Usage_Hours"]
    + df["Sleep_Hours_Per_Night"]
)


# 3. Create Social Media Usage Category
def usage_category(hours):

    if pd.isna(hours):
        return "Unknown"

    elif hours < 2:
        return "Low"

    elif hours < 5:
        return "Medium"

    else:
        return "High"


df["Usage_Category"] = df["Avg_Daily_Usage_Hours"].apply(
    usage_category
)


# 4. Create Unlocks Per Usage Hour
df["Unlocks_Per_Hour"] = np.where(
    df["Avg_Daily_Usage_Hours"] > 0,
    df["Daily_Unlocks"] / df["Avg_Daily_Usage_Hours"],
    np.nan
)


# 5. Encode Stress Level
stress_order = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Very High": 3
}

df["Stress_Level_Encoded"] = df["Stress_Level"].map(
    stress_order
)


# 6. Display new features
print("\nDataset After Feature Engineering:")
print(df.head())

print("\nNew Dataset Shape:", df.shape)


# 7. Check missing values in new features
print("\nMissing Values:")
print(df[
    [
        "Total_Tracked_Hours",
        "Usage_Category",
        "Unlocks_Per_Hour",
        "Stress_Level_Encoded"
    ]
].isnull().sum())


# 8. Save the new dataset
df.to_csv(
    "dataset/mental_health_engineered.csv",
    index=False
)

print("\nFeature Engineering Completed!")
print("New dataset saved successfully.")
