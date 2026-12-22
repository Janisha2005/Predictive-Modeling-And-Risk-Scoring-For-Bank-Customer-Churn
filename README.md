# Bank Customer Churn Prediction and Risk Scoring

A machine-learning project that estimates the probability of bank customer churn and translates the predicted probability into an interpretable risk score. A Streamlit application provides an interactive interface for evaluating an individual customer and exploring risk distributions from a supplied predictions file.

## Problem

Customer attrition can affect revenue and long-term customer relationships. This project explores how historical customer attributes can be used to estimate churn risk and support further investigation by analysts.

## Application Features

- **Risk Calculator:** accepts customer attributes, applies the project's feature engineering, and displays churn probability, a 0–100 risk score, and a risk category.
- **Risk Distribution:** reads `risk_predictions.csv` when available and displays counts by risk category. If actual churn labels are present, it also calculates observed churn rates by category.
- **Feature Information:** documents the input and engineered features.
- **About Project:** describes the modelling and explainability methods.

## Feature Engineering

- `BalanceSalaryRatio`
- `ProductDensity`
- `EngagementProductInteraction`
- `AgeTenureInteraction`

The prediction interface expects a trained model at `final_model.pkl` that is compatible with the feature schema used by the application.

## Risk Categories

| Category | Score interval |
|---|---:|
| Low | 0–29 |
| Moderate | 30–59 |
| High | 60–79 |
| Very High | 80–100 |

These are project-defined operational thresholds, not validated banking or regulatory standards.

## Models and Explainability

The project documentation identifies Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost as models considered during experimentation. The project also describes feature importance, SHAP, and Partial Dependence Plots as explainability methods. Refer to the experiment notebooks or reports for the exact selected model and evaluation results.

## Tech Stack

Python, Streamlit, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, and XGBoost.

## Run Locally

1. Clone this repository.
2. Create and activate a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`.
4. Ensure `final_model.pkl` is present in the project directory. Add `risk_predictions.csv` to use the Risk Distribution page.
5. Start the application: `streamlit run app.py`.

## Limitations

- Predictions depend on the training data, preprocessing, and feature schema used to create `final_model.pkl`.
- The displayed risk bands are project-defined thresholds.
- This is an academic decision-support prototype, not a production banking risk system.
- Model performance and business impact should be assessed using a documented holdout evaluation, calibration analysis, and domain review before real-world use.

## Author

Janisha S · [GitHub](https://github.com/Janisha2005) · [LinkedIn](https://www.linkedin.com/in/s-janisha) · [Portfolio](https://janisha2005.github.io/Janisha-S-Portfolio/)
