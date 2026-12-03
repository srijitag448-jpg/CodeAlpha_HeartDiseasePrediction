
import pandas as pd
from pathlib import Path

folder = Path(__file__).parent

# Load the original combined dataset
df = pd.read_csv(folder / "combined_heart.csv")

print("=" * 60)
print("       CLEANING COMBINED HEART DATASET")
print("=" * 60)

print("\nOriginal dataset shape:", df.shape)

# 1. Convert suspicious zero measurements to missing values
# These changes apply only to the cleaned copy.
df["chol"] = df["chol"].replace(0, pd.NA)
df["trestbps"] = df["trestbps"].replace(0, pd.NA)

# 2. Remove features with excessive missing values
# Keep dataset_source for later evaluation, not model input.
excluded_features = ["ca", "thal"]

df = df.drop(columns=excluded_features)

# 3. Keep the original source column for group-based evaluation
# Do not use this column as a model prediction feature.

# 4. Save the cleaned dataset
output_path = folder / "heart_cleaned_920.csv"
df.to_csv(output_path, index=False)

print("\nCleaned dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum().to_string())

print("\nTarget distribution:")
print(df["target"].value_counts().sort_index())

print("\nRecords by hospital:")
print(df["dataset_source"].value_counts())

print("\nFiles saved:")
print(output_path.name)

print("\nDATA CLEANING COMPLETED")
