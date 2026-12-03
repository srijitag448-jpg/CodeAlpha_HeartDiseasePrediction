
import pandas as pd
from pathlib import Path

# The 14 columns used by the UCI Heart Disease datasets
column_names = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# Dataset file names
dataset_files = {
    "Cleveland": "heart.csv",
    "Hungary": "hungarian.data",
    "Switzerland": "switzerland.data",
    "VA Long Beach": "va.data"
}

all_data = []

print("=" * 65)
print("       UCI HEART DISEASE DATASET INSPECTION")
print("=" * 65)

for dataset_name, file_name in dataset_files.items():

    print(f"\n\nDATASET: {dataset_name}")
    print("-" * 65)

    file_path = Path(__file__).parent / file_name

    try:
        df = pd.read_csv(
            file_path,
            header=None,
            names=column_names,
            na_values="?",
            skipinitialspace=True
        )

        # Convert columns to numeric where possible
        for column in column_names:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        print("Shape:", df.shape)

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nTarget distribution:")
        print(df["target"].value_counts(dropna=False).sort_index())

        print("\nTotal missing values:", df.isnull().sum().sum())

        all_data.append(df)

    except Exception as error:
        print("ERROR reading dataset:", error)

print("\n\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)

if len(all_data) == 4:
    print("All four datasets were successfully read.")
else:
    print("WARNING: Not all four datasets were read.")
