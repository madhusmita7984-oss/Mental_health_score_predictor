import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data.csv")

print(df.head())

print(df["Sleep_Hours_Per_Night"].describe())

plt.hist(df["Sleep_Hours_Per_Night"], bins=10)
plt.xlabel("Sleep Hours")
plt.ylabel("Number of Students")
plt.title("Sleep Hours Distribution")
plt.show()

print(df["Most_Used_Platform"].value_counts())

df["Most_Used_Platform"].value_counts().plot(kind="bar")

plt.title("Most Used Social Media Platforms")
plt.xlabel("Platform")
plt.ylabel("Number of Students")
plt.show()

plt.scatter(
    df["Sleep_Hours_Per_Night"],
    df["Mental_Health_Score"]
)

plt.xlabel("Sleep Hours")
plt.ylabel("Mental Health Score")
plt.title("Sleep Hours vs Mental Health Score")
plt.show()


#------------------------

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()