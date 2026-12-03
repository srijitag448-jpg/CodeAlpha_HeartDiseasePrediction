
import pandas as pd
from pathlib import Path

# ------------------------------------------
# COLUMN NAMES
# ------------------------------------------

column_names = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# ------------------------------------------
# DATASET FILES
# ------------------------------------------

dataset_files = {
    "Cleveland": "heart.csv",
    "Hungary": "hungarian.data",
    "Switzerland": "switzerland.data",
    "VA Long Beach": "va.data"
}

folder = Path(__file__).parent
all_datasets = []

# ------------------------------------------
# LOAD EACH DATASET
# ------------------------------------------

for source, filename in dataset_files.items():

    print(f"Loading {source}...")

    file_path = folder / filename

    df = pd.read_csv(
        file_path,
        header=None,
        names=column_names,
        na_values=["?"],
        skipinitialspace=True
    )

    # Convert columns to numeric
    for column in column_names:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Keep hospital/source information
    df["dataset_source"] = source

    all_datasets.append(df)

# ------------------------------------------
# COMBINE ALL FOUR DATASETS
# ------------------------------------------

combined_df = pd.concat(
    all_datasets,
    ignore_index=True
)

print("\nCombined dataset shape:")
print(combined_df.shape)

# ------------------------------------------
# REMOVE RECORDS WITHOUT A VALID TARGET
# ------------------------------------------

before = len(combined_df)

combined_df = combined_df.dropna(
    subset=["target"]
).copy()

print("\nRecords removed due to missing target:")
print(before - len(combined_df))

# Target should contain only values 0, 1, 2, 3, 4
valid_targets = [0, 1, 2, 3, 4]

combined_df = combined_df[
    combined_df["target"].isin(valid_targets)
].copy()

# ------------------------------------------
# CONVERT TARGET INTO BINARY CLASS
# ------------------------------------------

combined_df["target"] = (
    combined_df["target"] > 0
).astype(int)

# ------------------------------------------
# CHECK DUPLICATE RECORDS
# ------------------------------------------

feature_columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

print("\nExact duplicate feature rows:")
print(
    combined_df.duplicated(
        subset=feature_columns
    ).sum()
)

# Do not automatically delete duplicates:
# two different patients may have identical measurements.

# ------------------------------------------
# MISSING VALUE REPORT
# ------------------------------------------

print("\nMissing values in each column:")
print(combined_df.isnull().sum())

print("\nMissing value percentages:")
print(
    (combined_df.isnull().mean() * 100).round(2)
)

# ------------------------------------------
# TARGET DISTRIBUTION
# ------------------------------------------

print("\nBinary target distribution:")
print(combined_df["target"].value_counts().sort_index())

# ------------------------------------------
# DATASET SOURCE DISTRIBUTION
# ------------------------------------------

print("\nRecords from each hospital:")
print(combined_df["dataset_source"].value_counts())

# ------------------------------------------
# SAVE COMBINED DATASET
# ------------------------------------------

output_path = folder / "combined_heart.csv"

combined_df.to_csv(
    output_path,
    index=False
)

print("\n===================================")
print("DATASET COMBINATION COMPLETED!")
print("===================================")

print("Output file:", output_path.name)
print("Total records:", len(combined_df))
print("Total columns:", len(combined_df.columns))
print("===================================")
