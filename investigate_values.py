
import pandas as pd
from pathlib import Path

folder = Path(__file__).parent
df = pd.read_csv(folder / "combined_heart.csv")

print("=" * 60)
print("       HEART DATASET VALUE INVESTIGATION")
print("=" * 60)

# 1. Investigate zero values in important features
check_columns = ["trestbps", "chol", "thalach"]

print("\n1. ZERO VALUES")
for col in check_columns:
    zero_count = (df[col] == 0).sum()
    print(f"{col}: {zero_count} zero values")

# 2. Display records containing zero values
print("\n2. RECORDS WITH ZERO VALUES")
for col in check_columns:
    print(f"\n--- {col} == 0 ---")
    print(
        df.loc[df[col] == 0,
               [col, "target", "dataset_source"]]
        .to_string(index=False)
    )

# 3. Check duplicates
features = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

print("\n3. DUPLICATE COUNTS")
print(
    "Exact duplicate rows including source:",
    df.duplicated().sum()
)
print(
    "Duplicate feature rows:",
    df.duplicated(subset=features).sum()
)

# 4. Check source-wise zero values
print("\n4. ZERO VALUES BY HOSPITAL")
for col in check_columns:
    print(f"\n{col}")
    print(
        df.assign(is_zero=df[col] == 0)
        .groupby("dataset_source")["is_zero"]
        .sum()
    )

print("\nINVESTIGATION COMPLETED")
