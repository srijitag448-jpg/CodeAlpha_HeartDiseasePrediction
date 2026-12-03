from functools import lru_cache
from pathlib import Path
import math

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, Response


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model_expanded.joblib"
FEATURES_PATH = BASE_DIR / "model_features.txt"
DATA_PATH = BASE_DIR / "heart_cleaned_920.csv"
VALIDATION_SUMMARY_PATH = BASE_DIR / "hospital_validation_summary.csv"
VALIDATION_RESULTS_PATH = BASE_DIR / "hospital_validation_results.csv"

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
]

NUMERIC_RANGES = {
    "age": (1, 120),
    "trestbps": (50, 250),
    "chol": (50, 700),
    "thalach": (50, 250),
    "oldpeak": (0, 10),
}
CATEGORICAL_VALUES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
}
VALIDATION_METRICS = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
REQUIRED_DATASET_COLUMNS = set(FEATURES + ["target", "dataset_source"])

app = Flask(__name__)
app.json.sort_keys = False


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "The saved model file heart_disease_model_expanded.joblib is missing."
        )
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError("The model feature list model_features.txt is missing.")

    saved_features = [
        line.strip()
        for line in FEATURES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if saved_features != FEATURES:
        raise ValueError("model_features.txt does not match the app's 11 input features.")

    model = joblib.load(MODEL_PATH)
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != FEATURES:
        raise ValueError("The saved model's feature order does not match the app.")
    return model


@lru_cache(maxsize=1)
def load_dataset():
    if not DATA_PATH.is_file():
        raise FileNotFoundError("The project dataset heart_cleaned_920.csv is missing.")
    dataset = pd.read_csv(DATA_PATH)
    missing_columns = sorted(REQUIRED_DATASET_COLUMNS.difference(dataset.columns))
    if missing_columns:
        raise ValueError(
            "The project dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if dataset.empty or dataset["target"].isna().any():
        raise ValueError("The project dataset is empty or has missing target labels.")
    return dataset


def _validation_rows(path, required_columns):
    if not path.is_file():
        return []

    results = pd.read_csv(path)
    if not set(required_columns).issubset(results.columns):
        raise ValueError(f"{path.name} does not contain its required validation columns.")

    rows = []
    for _, row in results.iterrows():
        item = {"Model": str(row["Model"])}
        if "Hospital" in required_columns:
            item["Hospital"] = str(row["Hospital"])
        for metric in VALIDATION_METRICS:
            if metric in required_columns:
                value = pd.to_numeric(row[metric], errors="coerce")
                if pd.isna(value) or not math.isfinite(float(value)):
                    raise ValueError(f"{path.name} contains an invalid {metric} value.")
                item[metric] = float(value)
        rows.append(item)
    return rows


def build_analytics():
    dataset = load_dataset()
    target_values = set(pd.to_numeric(dataset["target"], errors="raise").unique())
    if not target_values.issubset({0, 1}):
        raise ValueError("The dataset contains target labels other than 0 and 1.")

    class_counts = dataset["target"].value_counts().to_dict()
    sources = dataset["dataset_source"].value_counts()
    age_groups = [
        ("Under 40", lambda age: age < 40),
        ("40–49", lambda age: 40 <= age < 50),
        ("50–59", lambda age: 50 <= age < 60),
        ("60–69", lambda age: 60 <= age < 70),
        ("70+", lambda age: age >= 70),
    ]
    age_distribution = []
    for label, belongs_to_group in age_groups:
        group = dataset.loc[dataset["age"].map(belongs_to_group)]
        age_distribution.append(
            {
                "group": label,
                "class_0": int((group["target"] == 0).sum()),
                "class_1": int((group["target"] == 1).sum()),
            }
        )

    return {
        "dataset": {
            "records": int(len(dataset)),
            "feature_count": len(FEATURES),
            "source_count": int(dataset["dataset_source"].nunique()),
            "class_counts": {
                "0": int(class_counts.get(0, 0)),
                "1": int(class_counts.get(1, 0)),
            },
            "sources": [
                {"name": str(name), "records": int(count)}
                for name, count in sources.items()
            ],
            "age_distribution": age_distribution,
        },
        "validation": {
            "summary": _validation_rows(
                VALIDATION_SUMMARY_PATH,
                ["Model", *VALIDATION_METRICS],
            ),
            "by_source": _validation_rows(
                VALIDATION_RESULTS_PATH,
                ["Hospital", "Model", *VALIDATION_METRICS],
            ),
        },
    }


def validate_features(payload):
    if not isinstance(payload, dict):
        return None, "Feature values must be submitted as a JSON object."
    missing = [feature for feature in FEATURES if feature not in payload]
    if missing:
        return None, "Missing required feature values: " + ", ".join(missing)

    values = {}
    for feature, (minimum, maximum) in NUMERIC_RANGES.items():
        value = payload[feature]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{feature} must be a number."
        if not math.isfinite(float(value)) or not minimum <= value <= maximum:
            return None, f"{feature} must be between {minimum} and {maximum}."
        if feature == "age" and not float(value).is_integer():
            return None, "age must be a whole number."
        values[feature] = int(value) if feature == "age" else float(value)

    for feature, allowed_values in CATEGORICAL_VALUES.items():
        value = payload[feature]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not float(value).is_integer()
            or int(value) not in allowed_values
        ):
            allowed = ", ".join(str(item) for item in sorted(allowed_values))
            return None, f"{feature} must be one of: {allowed}."
        values[feature] = int(value)

    return {feature: values[feature] for feature in FEATURES}, None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/analytics")
def analytics():
    try:
        return jsonify(build_analytics())
    except (OSError, ValueError, pd.errors.ParserError):
        app.logger.exception("Unable to load project analytics.")
        return jsonify(error="Project analytics could not be loaded from the available CSV files."), 503


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Submit the 11 feature values as a JSON object."), 400

    values, validation_error = validate_features(payload)
    if validation_error:
        return jsonify(error=validation_error), 400

    input_data = pd.DataFrame([values], columns=FEATURES)
    try:
        model = load_model()
        prediction = int(model.predict(input_data)[0])
        class_scores = None
        predicted_score = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            class_scores = {
                str(int(class_label)): float(probability) * 100
                for class_label, probability in zip(model.classes_, probabilities)
            }
            predicted_score = class_scores.get(str(prediction))

        return jsonify(
            {
                "prediction": prediction,
                "class_scores": class_scores,
                "predicted_score": predicted_score,
                "features": values,
            }
        )
    except Exception:
        app.logger.exception("The saved model could not generate a prediction.")
        return jsonify(error="The saved model could not generate an output for these inputs."), 500


@app.post("/api/report")
def report():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Submit an assessment result as a JSON object."), 400
    values, validation_error = validate_features(payload.get("features", {}))
    if validation_error:
        return jsonify(error=validation_error), 400

    prediction = payload.get("prediction")
    class_scores = payload.get("class_scores")
    if isinstance(prediction, bool) or not isinstance(prediction, int):
        return jsonify(error="The prediction class is invalid."), 400

    report_data = pd.DataFrame([values], columns=FEATURES)
    report_data["predicted_class"] = prediction
    if isinstance(class_scores, dict):
        for label in ("0", "1"):
            score = class_scores.get(label)
            if score is not None:
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(float(score))
                    or not 0 <= score <= 100
                ):
                    return jsonify(error="The model score in the report is invalid."), 400
                report_data[f"class_{label}_model_score_percent"] = round(float(score), 2)

    return Response(
        report_data.to_csv(index=False),
        mimetype="text/csv",
        headers={"Content-Disposition": 'attachment; filename="heart_disease_model_output.csv"'},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
