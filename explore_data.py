import pandas as pd

column_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "target"
]

df = pd.read_csv(
    "heart.csv",
    header=None,
    names=column_names,
    na_values="?"
)

print("\nFIRST FIVE ROWS:")
print(df.head())

print("\nDATASET INFORMATION:")
df.info()

print("\nDATASET SHAPE:")
print(df.shape)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nTARGET VALUE COUNTS:")
print(df["target"].value_counts().sort_index())