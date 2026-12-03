
import pandas as pd
from pathlib import Path

folder = Path(__file__).parent
df = pd.read_csv(folder / "combined_heart.csv")

print("=" * 60)
print("       HEART DATASET QUALITY CHECK")
print("=" * 60)

# 1. Records and classes per hospital
print("\n1. RECORDS AND TARGET DISTRIBUTION BY HOSPITAL")

print(
    pd.crosstab(
        df["dataset_source"],
        df["target"],
        margins=True
    )
)

# 2. Missing values by hospital
print("\n2. MISSING VALUE PERCENTAGE BY HOSPITAL")

features = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

missing_by_source = (
    df.groupby("dataset_source")[features]
    .apply(lambda group: group.isnull().mean() * 100)
)

print(missing_by_source.round(1).to_string())

# 3. Investigate duplicate feature rows
print("\n3. DUPLICATE FEATURE ROWS")

duplicate_mask = df.duplicated(
    subset=features,
    keep=False
)

duplicates = df.loc[
    duplicate_mask,
    features + ["target", "dataset_source"]
].sort_values(features)

if duplicates.empty:
    print("No duplicate feature rows found.")
else:
    print(duplicates.to_string(index=False))

# 4. Check feature value ranges
print("\n4. FEATURE VALUE RANGES")

print(df[features].describe().round(2).to_string())

# 5. Save quality reports
missing_by_source.to_csv(
    folder / "missing_values_by_hospital.csv"
)

duplicates.to_csv(
    folder / "duplicate_records_review.csv",
    index=False
)

print("\n5. REPORTS SAVED")
print("missing_values_by_hospital.csv")
print("duplicate_records_review.csv")

print("\nQUALITY CHECK COMPLETED")
