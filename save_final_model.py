
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

folder = Path(__file__).parent
df = pd.read_csv(folder / "heart_cleaned_920.csv")

# Keep hospital source and target out of the model inputs.
X = df.drop(columns=["target", "dataset_source"])
y = df["target"]

numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope"]

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])

# Train the final pipeline using all 920 records.
model.fit(X, y)

# Save as a separate file so the old model remains safe.
model_path = folder / "heart_disease_model_expanded.joblib"
joblib.dump(model, model_path)

# Save the model's expected input features.
with open(folder / "model_features.txt", "w") as file:
    file.write("\n".join(X.columns))

print("=" * 55)
print("       FINAL MODEL SAVED SUCCESSFULLY")
print("=" * 55)
print("Training records:", len(X))
print("Input features:", len(X.columns))
print("Algorithm: Logistic Regression")
print("Model file:", model_path.name)
print("\nFeatures:")
for feature in X.columns:
    print("-", feature)

# Verify that the saved model can be loaded.
loaded_model = joblib.load(model_path)
sample_prediction = loaded_model.predict(X.iloc[[0]])

print("\nModel loading test: SUCCESS")
print("Sample prediction:", int(sample_prediction[0]))
print("\nFINAL MODEL READY")
