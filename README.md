# Bank Customer Churn Prediction and Risk Scoring

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-EC6B23?style=flat-square" alt="XGBoost">
  <img src="https://img.shields.io/badge/SHAP-Explainability-5B8FF9?style=flat-square" alt="SHAP">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
</p>


An end-to-end machine-learning project that estimates bank customer churn probability and converts the output into an interpretable 0–100 risk score. The repository includes analysis notebooks, prepared train/test data, serialized model artefacts, explainability outputs, and a Streamlit dashboard.

## Business problem

Customer attrition can reduce revenue and weaken long-term customer relationships. This project investigates whether customer demographics, account activity, product usage, and financial attributes can help identify customers with higher predicted churn probability.

The intended use is analyst decision support: prioritising further investigation, not automatically deciding how a bank should treat an individual customer.

## Dataset

- File: `European_Bank.csv`
- The project uses a bank-customer churn dataset with customer, account, and demographic attributes.
- Target: `Exited` (whether the customer left).
- The notebooks cover exploratory analysis, preprocessing and feature engineering, model evaluation/risk scoring, and explainability.

## Modelling workflow

1. Explore the dataset and target distribution.
2. Prepare the training and test data.
3. Engineer additional features:
   - `BalanceSalaryRatio`
   - `ProductDensity`
   - `EngagementProductInteraction`
   - `AgeTenureInteraction`
4. Compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
5. Select and evaluate models using training cross-validation and a held-out test set.
6. Examine feature importance, SHAP outputs, and Partial Dependence Plots.
7. Use the saved model in the Streamlit risk calculator.

## Held-out model comparison

The committed `model_comparison.csv` reports the following test-set results:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.8675 | 0.7817 | 0.4840 | 0.5979 | 0.8680 |
| XGBoost | 0.8690 | 0.7821 | 0.4939 | 0.6054 | 0.8666 |
| Random Forest | 0.8685 | 0.7880 | 0.4840 | 0.5997 | 0.8545 |
| Decision Tree | 0.8585 | 0.7696 | 0.4349 | 0.5557 | 0.8368 |
| Logistic Regression | 0.8060 | 0.5704 | 0.1892 | 0.2841 | 0.7735 |

XGBoost has the highest accuracy and F1 in this comparison; Gradient Boosting has the highest ROC-AUC. The choice of model depends on the operational objective and the cost of missed churn cases versus false alerts. These are project test results, not independently audited production results.

## Risk scoring

The dashboard converts predicted probability into a 0–100 score:

`risk score = predicted churn probability × 100`

| Project category | Score |
|---|---:|
| Low | 0–29 |
| Moderate | 30–59 |
| High | 60–79 |
| Very High | 80–100 |

These thresholds are project-defined presentation bands. They are not regulatory, industry-standard, or empirically validated intervention thresholds.

## Explainability

The repository includes feature-importance outputs, SHAP summaries, individual-customer SHAP data, and Partial Dependence Plot images. These tools help inspect model behaviour; they do not establish causation.

## Streamlit dashboard

The app provides:
- **Risk Calculator:** enter customer attributes and view predicted churn probability, score, and category.
- **Risk Distribution:** inspect the supplied prediction distribution.
- **Feature Information:** review input and engineered features.
- **About Project:** read the modelling context.

Run locally:

```bash
git clone https://github.com/Janisha2005/Predictive-Modeling-And-Risk-Scoring-For-Bank-Customer-Churn.git
cd Predictive-Modeling-And-Risk-Scoring-For-Bank-Customer-Churn
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app.py
```

The application expects `final_model.pkl` and optionally reads `risk_predictions.csv`; both are included in the repository. Load trusted model artefacts only, because pickle/joblib files can execute code during deserialization.

## Repository guide

- `01_EDA.ipynb` — exploratory data analysis.
- `02_Preprocessing_and_Feature_Engineering.ipynb` — preprocessing and feature construction.
- `03_All_Models_Evaluation_and_Risk_Scoring.ipynb` — model comparison and risk scoring.
- `04_Explainability_and_Final_Analysis.ipynb` — explainability and final analysis.
- `app.py` — Streamlit interface.
- `model_comparison.csv`, `cross_validation_results.csv`, and explainability CSV/PNG files — saved analysis outputs.

## Limitations

- Churn prediction is probabilistic; a high score does not mean a customer will definitely leave.
- Recall is below 0.50 for the top-performing models in the reported comparison, so many churn cases may be missed at the evaluated operating point.
- Risk categories are illustrative and should be calibrated and validated with business stakeholders before operational use.
- SHAP and feature-importance results describe model associations, not causal drivers.
- This is an academic decision-support prototype, not a production banking risk platform.

## Author

Janisha S · [GitHub](https://github.com/Janisha2005) · [LinkedIn](https://www.linkedin.com/in/s-janisha) · [Portfolio](https://janisha2005.github.io/Janisha-S-Portfolio/)
