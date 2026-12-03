
import joblib

# Load the trained Logistic Regression pipeline
model = joblib.load("logistic_regression.joblib")

# Save it using a simple final model filename
joblib.dump(model, "heart_disease_model.joblib")

print("Best model saved successfully!")
print("Model: Logistic Regression")
print("File: heart_disease_model.joblib")
