# Heart Disease Prediction using Machine Learning

## Overview
This project focuses on predicting the presence of heart disease using machine learning models trained on patient clinical data.

The project compares multiple classification algorithms and prioritizes recall to minimize missed diagnoses in a healthcare setting.

---

## Objective
Build a machine learning system capable of predicting whether a patient has heart disease based on clinical measurements.

---

## Dataset Features

| Feature | Description |
|---------|-------------|
| age | Age of patient |
| sex | Gender |
| chest pain type | Chest pain category |
| resting bp s | Resting blood pressure |
| cholesterol | Serum cholesterol |
| fasting blood sugar | Blood sugar >120 mg/dL |
| resting ecg | ECG results |
| max heart rate | Maximum heart rate achieved |
| exercise angina | Exercise-induced angina |
| oldpeak | ST depression |
| ST slope | Slope of ST segment |

Target:
- 0 → No Heart Disease
- 1 → Heart Disease

---

## Machine Learning Workflow

1. Data Loading
2. Exploratory Data Analysis
3. Data Preprocessing
4. Model Training
5. Model Evaluation
6. Feature Importance Analysis
7. SHAP Explainability

---

## Models Used

- Logistic Regression
- Random Forest
- XGBoost

---

## Results

| Model | Accuracy | ROC-AUC |
|------|-----------|----------|
| Logistic Regression | 84% | 0.90 |
| Random Forest | 93% | 0.97 |
| XGBoost | 92% | 0.96 |

---

## Key Insights

- ST slope is the most influential feature
- Chest pain type strongly affects prediction
- Lower max heart rate is associated with higher risk
- Ensemble models significantly outperform linear models

---

## Explainability

SHAP analysis was used to interpret predictions and understand feature contributions toward heart disease detection.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn

---

## Project Structure

``` id="q7k0vr"
Heart-Disease-Prediction/
│
├── heart.csv
├── heart_disease_prediction.py
├── heart_disease_model.pkl
├── README.md
└── requirements.txt
```

---

## ▶️ How to Run

Install dependencies:

```bash id="n9mj74"
pip install -r requirements.txt
```

Run the project:

```bash id="mkjwwd"
python heart_disease_prediction.py
```

---

## Future Improvements

- Streamlit deployment
- Hyperparameter tuning
- Real-world healthcare integration
- Advanced ensemble optimization

---

## Author

Jothish S