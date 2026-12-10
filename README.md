# FundScope (`credit-risk-app`)

**FundScope** is an interactive Streamlit credit risk decision-support prototype designed to assist loan officers in evaluating borrower default risk. It loads a trained **Random Forest** pipeline (`rf_pipeline_engineered.pkl`, with automatic fallback to `rf_pipeline_baseline.pkl`), computes engineered tenure and experience ratios, estimates default probability, and assigns actionable risk tiers.

**Live App:** [Launch FundScope on Streamlit](https://credit-risk-app-m4deudswt7sjmnkejz9ufu.streamlit.app)

---

## Features & Decision Workflow

- **Borrower Risk Scoring:** Accepts applicant financial, demographic, and employment inputs and outputs an estimated probability of default.
- **Feature Engineering:** Computes tenure-to-age and job-stability ratios at inference time when using the engineered pipeline (`rf_pipeline_engineered.pkl`).
- **Actionable Risk Tiers:** Maps predicted default probabilities into clear risk tiers (such as Low, Moderate, and High Risk) to support manual underwriting review.
- **Model Fallback:** Automatically defaults to `rf_pipeline_baseline.pkl` if the engineered pipeline artifact is unavailable.


## Target Definition

- **Target Column:** `Risk_Flag`
- **Positive Class (`1` = Default / High Risk):** Borrower defaulted on loan obligations or flagged as high credit risk.
- **Negative Class (`0` = Non-Default / Low Risk):** Borrower repaid within terms without default.
- **Baseline Class Distribution:** Observed baseline default rate of roughly **12.4%** in `app.py` (imbalanced binary classification).

---

## Project Structure

```text
credit-risk-app/
├── app.py                        # Main Streamlit application and scoring interface
├── rf_pipeline_engineered.pkl    # Primary Random Forest pipeline with engineered features
├── rf_pipeline_baseline.pkl      # Fallback baseline Random Forest pipeline
├── requirements.txt              # Python package dependencies
└── README.md                     # Project documentation
