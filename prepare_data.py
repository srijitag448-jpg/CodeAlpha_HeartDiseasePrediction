
import pandas as pd

# Column names
column_names = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# Load original dataset
df = pd.read_csv(
    "heart.csv",
    header=None,
    names=column_names,
    na_values="?"
)

print("Original dataset shape:", df.shape)

# Convert target into binary classification
# 0 = No heart disease
# 1, 2, 3, 4 = Heart disease present
df["target"] = (df["target"] > 0).astype(int)

# Display new target distribution
print("\nBinary target distribution:")
print(df["target"].value_counts())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Save prepared dataset
df.to_csv("heart_prepared.csv", index=False)

print("\nPrepared dataset saved successfully!")
print("File name: heart_prepared.csv")
print("Final dataset shape:", df.shape)
