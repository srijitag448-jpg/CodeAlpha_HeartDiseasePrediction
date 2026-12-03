# ❤️ CardioPredict – Heart Disease Prediction System

\<p align="center">   \*\*An AI-powered healthcare analytics application for heart disease prediction\*\* \</p>

\<p align="center">   Python • Machine Learning • Flask • HTML • CSS • JavaScript • Plotly \</p>

---

## 📌 About the Project

**CardioPredict** is a machine learning-based heart disease prediction application designed to analyze important cardiovascular health indicators and estimate the likelihood of heart disease.

The project uses a trained Logistic Regression model with a preprocessing pipeline to analyze 11 medical features and generate predictions through an interactive web interface.

It also provides data visualizations, model performance analysis, and educational information about heart health.

This project was developed as part of the **CodeAlpha Machine Learning Internship**.

## ✨ Key Features

- ❤️ **Heart Disease Prediction:** Predicts the dataset class using a trained ML model.
- 📊 **Interactive Dashboard:** Displays important health and dataset statistics.
- 📝 **Patient Input Form:** Organized form for entering 11 medical features.
- 📈 **Data Visualization:** Interactive charts for age, cholesterol, blood pressure, chest pain, and other health indicators.
- 🧠 **Model Performance:** Displays evaluation metrics and validation results.
- 🫀 **Medical Illustrations:** Visual information about heart anatomy and cardiovascular disease.
- 📚 **Health Education:** Provides information about symptoms, risk factors, and prevention.
- 📥 **Prediction Reports:** Allows users to download prediction results.

## 🛠️ Technology Stack

| Technology        | Purpose                       |
| ----------------- | ----------------------------- |
| Python            | Backend and ML integration    |
| Flask             | Web application backend       |
| HTML5             | Frontend structure            |
| CSS3              | Styling and responsive design |
| JavaScript        | Interactive functionality     |
| Scikit-learn      | Machine learning              |
| Pandas & NumPy    | Data processing               |
| Plotly / Chart.js | Data visualization            |
| Joblib            | Model loading                 |

## 🤖 Machine Learning Model

The application uses a trained **Logistic Regression model** with preprocessing.

**Model file:** `heart_disease_model_expanded.joblib`

The model uses the following 11 input features:

1. Age
2. Sex
3. Chest Pain Type (cp)
4. Resting Blood Pressure (trestbps)
5. Serum Cholesterol (chol)
6. Fasting Blood Sugar (fbs)
7. Resting ECG (restecg)
8. Maximum Heart Rate (thalach)
9. Exercise-Induced Angina (exang)
10. ST Depression (oldpeak)
11. Slope of Peak Exercise ST Segment (slope)

The model was selected using hospital-wise validation to evaluate how well it generalizes across different dataset sources.

## 📂 Dataset Information

The project uses a combined heart disease dataset containing **920 records** from four sources:

- Cleveland
- Hungary
- Switzerland
- VA Long Beach

The dataset contains medical measurements and a target variable indicating the presence or absence of heart disease.

Data preprocessing and missing-value handling are incorporated into the model pipeline.

## 📊 Model Evaluation

The Logistic Regression model was selected based on hospital-wise validation.

| Evaluation Metric | Average Result |
| ----------------- | -------------: |
| Accuracy          |         76.11% |
| Precision         |         80.95% |
| Recall            |         79.14% |
| F1-Score          |         79.43% |
| ROC-AUC           |         81.15% |

*These values represent average hospital-wise validation results, not independent clinical validation or guaranteed real-world performance.*

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd CodeAlpha_HeartDiseasePrediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

For the Flask version:

```bash
python app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://127.0.0.1:5000
```

Make sure the trained model file is present in the expected project location.

## 📁 Project Structure

```text
CodeAlpha_HeartDiseasePrediction/
│
├── app.py
├── requirements.txt
├── heart_disease_model_expanded.joblib
├── heart_cleaned_920.csv
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│
└── README.md
```

*The structure may vary depending on the final implementation.*

## 🎯 Project Objectives

- Apply machine learning to a real-world healthcare-related problem.
- Understand medical dataset preprocessing and feature selection.
- Develop and evaluate a classification model.
- Build an interactive full-stack web application.
- Present model predictions and dataset insights through visualizations.
- Demonstrate practical applications of AI and machine learning.

## 🔮 Future Improvements

- Integration of additional machine learning algorithms.
- More extensive external validation.
- Improved explainability using SHAP.
- Additional healthcare datasets.
- Enhanced accessibility and mobile experience.
- Secure integration with healthcare information systems, subject to appropriate privacy and clinical safeguards.

## ⚠️ Medical Disclaimer

CardioPredict is an educational machine learning project and is **not a clinically validated diagnostic tool**.

Its predictions are based on patterns learned from historical datasets. They must not be used as a substitute for professional medical advice, diagnosis, or treatment.

Always consult a qualified healthcare professional for medical evaluation.

## 👩‍💻 Internship Project

**Program:** CodeAlpha Machine Learning Internship

**Project:** Heart Disease Prediction System

**Domain:** Machine Learning | Healthcare Analytics | Full-Stack Development

---

\<p align="center">
&#x20; \*\*Built with ❤️ using Python and Machine Learning\*\*
\</p>
