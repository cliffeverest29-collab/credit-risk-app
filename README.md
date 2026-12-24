# FundScope (`credit-risk-app`)

**FundScope** is an interactive Streamlit credit risk decision-support prototype designed to assist loan officers in evaluating borrower default risk. It loads a trained **Random Forest** pipeline (`rf_pipeline_engineered.pkl`, with automatic fallback to `rf_pipeline_baseline.pkl`), computes engineered tenure and experience ratios, estimates default probability, and assigns illustrative risk tiers.

**Live App:** [Launch FundScope on Streamlit](https://credit-risk-app-m4deudswt7sjmnkejz9ufu.streamlit.app)

---

## Features & Decision Workflow

- **Borrower Risk Scoring:** Accepts applicant financial, demographic, and employment inputs and outputs an estimated probability of default.
- **Feature Engineering:** Computes tenure-to-age and job-stability ratios at inference time when using the engineered pipeline (`rf_pipeline_engineered.pkl`).
- **Illustrative Risk Tiers:** Maps predicted default probabilities into screening bands (`< 0.35` Low Risk, `0.35–0.65` Medium Risk, `>= 0.65` High Risk) to support manual underwriting triage rather than automated decisions.
- **Model Fallback:** Automatically defaults to `rf_pipeline_baseline.pkl` if the engineered pipeline artifact is unavailable.

---

##  Risk Thresholds

The probability cutoffs used in `app.py` (`0.35` and `0.65`) are **illustrative assumptions** explored during precision–recall review of a class-imbalanced dataset. They are **not** scientifically established, calibrated probabilities of default, or operationally validated credit policies.

- **Selection Basis:** Exploratory precision–recall trade-off inspection and triage usability.
- **Not Based On:** Institutional loss-given-default (LGD) data, funding costs, capital-adequacy rules  or regulatory approval.
- **Class-Weighting Caveat:** Models trained with balanced class weights shift predicted probabilities upward relative to raw historical default rates, so scores should not be read as calibrated default rates.
- **Validation & Data Note:** Evaluation metrics should be cross-checked with group-based splits (`StratifiedGroupKFold`) to account for repeated predictor profiles before drawing deployment conclusions.
- **Intended Use:** Decision-support screening alongside human underwriting review—not automated approval or rejection.

---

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
