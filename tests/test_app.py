import unittest
from unittest.mock import patch

import app as cardio_app


class FakeModel:
    classes_ = [0, 1]

    def predict(self, input_data):
        self.input_data = input_data.copy()
        return [1]

    def predict_proba(self, input_data):
        self.input_data = input_data.copy()
        return [[0.28, 0.72]]


def sample_features():
    return {
        "age": 50,
        "sex": 0,
        "cp": 1,
        "trestbps": 120,
        "chol": 200,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 1,
    }


class CardioPredictAppTests(unittest.TestCase):
    def setUp(self):
        cardio_app.app.config.update(TESTING=True)
        self.client = cardio_app.app.test_client()

    def test_dashboard_renders_form_and_static_assets(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        for feature in cardio_app.FEATURES:
            self.assertIn(f'name="{feature}"', page)
        self.assertIn("Heart health", page)
        self.assertIn("/static/css/styles.css", page)
        for asset in (
            "/static/js/app.js",
            "/static/images/heart-anatomy.svg",
            "/static/images/coronary-artery.svg",
            "/static/images/ecg-rhythm.svg",
        ):
            with self.subTest(asset=asset):
                self.assertEqual(self.client.get(asset).status_code, 200)

    def test_prediction_preserves_feature_order_and_returns_model_scores(self):
        model = FakeModel()
        with patch("app.load_model", return_value=model):
            response = self.client.post("/api/predict", json=sample_features())

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["prediction"], 1)
        self.assertAlmostEqual(result["class_scores"]["0"], 28.0)
        self.assertAlmostEqual(result["class_scores"]["1"], 72.0)
        self.assertEqual(list(result["features"]), cardio_app.FEATURES)
        self.assertEqual(list(model.input_data.columns), cardio_app.FEATURES)
        self.assertEqual(model.input_data.iloc[0]["age"], 50)

    def test_prediction_rejects_missing_or_out_of_range_features(self):
        missing = sample_features()
        del missing["slope"]
        response = self.client.post("/api/predict", json=missing)
        self.assertEqual(response.status_code, 400)
        self.assertIn("slope", response.get_json()["error"])

        invalid = sample_features()
        invalid["cp"] = 9
        response = self.client.post("/api/predict", json=invalid)
        self.assertEqual(response.status_code, 400)
        self.assertIn("cp", response.get_json()["error"])

    def test_analytics_uses_project_dataset_and_validation_csv(self):
        response = self.client.get("/api/analytics")

        self.assertEqual(response.status_code, 200)
        analytics = response.get_json()
        self.assertEqual(analytics["dataset"]["records"], 920)
        self.assertEqual(analytics["dataset"]["class_counts"], {"0": 411, "1": 509})
        self.assertEqual(analytics["dataset"]["source_count"], 4)
        self.assertEqual(len(analytics["validation"]["summary"]), 3)
        self.assertEqual(len(analytics["validation"]["by_source"]), 12)

    def test_report_endpoint_returns_csv_with_all_original_features(self):
        response = self.client.post(
            "/api/report",
            json={
                "features": sample_features(),
                "prediction": 1,
                "class_scores": {"0": 28.0, "1": 72.0},
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/csv", response.content_type)
        report = response.get_data(as_text=True)
        self.assertIn(",".join(cardio_app.FEATURES), report)
        self.assertIn("predicted_class", report)
        self.assertIn("class_1_model_score_percent", report)


if __name__ == "__main__":
    unittest.main()
