
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

folder = Path(__file__).parent
df = pd.read_csv(folder / "heart_cleaned_920.csv")

X = df.drop(columns=["target", "dataset_source"])
y = df["target"]
groups = df["dataset_source"]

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

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced"
    ),
    "HistGradient Boosting": HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, random_state=42
    )
}

results = []

print("=" * 70)
print("       LEAVE-ONE-HOSPITAL-OUT VALIDATION")
print("=" * 70)

for hospital in groups.unique():

    train_mask = groups != hospital
    test_mask = groups == hospital

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"\nHELD-OUT HOSPITAL: {hospital}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records:  {len(X_test)}")

    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        row = {
            "Hospital": hospital,
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC AUC": (
                roc_auc_score(y_test, probabilities)
                if y_test.nunique() == 2 else float("nan")
            )
        }

        results.append(row)

        print(
            f"{name}: "
            f"Accuracy={row['Accuracy']:.3f}, "
            f"F1={row['F1 Score']:.3f}, "
            f"AUC={row['ROC AUC']:.3f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    folder / "hospital_validation_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("AVERAGE RESULTS ACROSS FOUR HOSPITALS")
print("=" * 70)

summary = results_df.groupby("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
].mean().sort_values("F1 Score", ascending=False)

print(summary.round(4).to_string())

summary.to_csv(folder / "hospital_validation_summary.csv")

print("\nSaved:")
print("hospital_validation_results.csv")
print("hospital_validation_summary.csv")
print("\nHOSPITAL VALIDATION COMPLETED")
