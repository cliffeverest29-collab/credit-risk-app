# FundScope (`credit-risk-app`)

**Live App:** [Launch FundScope on Streamlit](https://credit-risk-app-m4deudswt7sjmnkejz9ufu.streamlit.app)


## Overview and Objectives

**FundScope** is an interactive Streamlit credit risk decision-support prototype designed to assist loan officers in evaluating borrower default risk. It loads a trained **Random Forest** pipeline (`rf_pipeline_engineered.pkl`, with automatic fallback to `rf_pipeline_baseline.pkl`), computes tenure and experience ratios at inference time, estimates default probability, and maps scores into illustrative screening bands.

**Core Objectives:**
- Build a reproducible credit risk scoring workflow 
- Compare tree, boosting, and ensemble models (`DecisionTreeClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, Random Forest variants, and `VotingClassifier`) under leak-aware validation.
- Surface precision–recall trade-offs, false-positive/false-negative implications, and non-validated threshold disclaimers clearly to reviewers and users.

-

##  Dataset Source and Description

- **Source File:** `CSE bank data project 1.csv` (uploaded to the repository).
- **Scale & Balance:** Approximately **252,000 records**, highly imbalanced at roughly **87.7% non-default** and **12.3% default** (with `app.py` referencing an observed baseline around **12.4%**).
- **Profile Cardinality:** Approximately **42,007 unique predictor profiles** once the applicant identifier (`Id`) and target (`Risk_Flag`) are excluded, leaving ~209,993 rows that repeat predictor combinations seen elsewhere in the table.
- **Core Features:** Income, age, total experience, marital status, house ownership, car ownership, cleaned text/categorical fields (`Profession`, `CITY`, `STATE`), `CURRENT_JOB_YRS`, and `CURRENT_HOUSE_YRS`, plus engineered ratios in `app.py` (`Income_per_Tenure` and `Experience_to_Age_Ratio`).

---

## Target Variable Definition

Low Risk: Recommended for standard underwriting review.

Medium Risk: Enhanced verification and manual assessment recommended.

High Risk: Referral for detailed assessment by a senior credit officer recommended.


1. Verify that `CSE bank data project 1.csv` is present in the repository root (as uploaded in the project files).
2. If cloning into a fresh environment without the CSV, copy `CSE bank data project 1.csv` from your course/project submission bundle or Drive storage into the root folder before running `loan_default_analysis.ipynb` or any retraining scripts.
3. For inference-only app runs, ensure `rf_pipeline_engineered.pkl` (primary) and/or `rf_pipeline_baseline.pkl` (fallback) are present in the root directory.

---

##  Installation Instructions

```bash
git clone <your-repo-url>
cd credit-risk-app
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
