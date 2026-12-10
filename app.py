from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="FundScope | Credit Risk Decision Support",
    page_icon="📊",
    layout="wide",
)

BASELINE_DEFAULT_RATE = 0.124  # 12.4% observed baseline from your dataset
ENGINEERED_MODEL_PATH = Path("rf_pipeline_engineered.pkl")
BASELINE_MODEL_PATH = Path("rf_pipeline_baseline.pkl")

PRESETS = {
    "Custom Input": {
        "age": 34,
        "annual_income": 65000.0,
        "loan_amount": 18000.0,
        "years_employed": 6.0,
        "years_at_address": 4.0,
    },
    "Sample: Lower Risk": {
        "age": 42,
        "annual_income": 95000.0,
        "loan_amount": 15000.0,
        "years_employed": 12.0,
        "years_at_address": 8.0,
    },
    "Sample: Moderate / Borderline": {
        "age": 29,
        "annual_income": 48000.0,
        "loan_amount": 22000.0,
        "years_employed": 3.0,
        "years_at_address": 2.0,
    },
    "Sample: Higher Risk": {
        "age": 24,
        "annual_income": 32000.0,
        "loan_amount": 28000.0,
        "years_employed": 1.0,
        "years_at_address": 0.5,
    },
}


@st.cache_resource
def load_pipeline():
    """Load engineered pipeline first, falling back to baseline pipeline."""
    if ENGINEERED_MODEL_PATH.exists():
        return joblib.load(ENGINEERED_MODEL_PATH), "Engineered Pipeline (`rf_pipeline_engineered.pkl`)"
    if BASELINE_MODEL_PATH.exists():
        return joblib.load(BASELINE_MODEL_PATH), "Baseline Pipeline (`rf_pipeline_baseline.pkl`)"
    return None, None


def build_feature_frame(raw: dict) -> pd.DataFrame:
    """Build input DataFrame; adjust column names and ratios to match your training data."""
    safe_age = max(raw["age"], 18)
    employment_tenure_ratio = round(raw["years_employed"] / safe_age, 4)
    address_stability_ratio = round(raw["years_at_address"] / safe_age, 4)
    loan_to_income = round(raw["loan_amount"] / max(raw["annual_income"], 1.0), 4)

    return pd.DataFrame(
        [
            {
                **raw,
                "employment_tenure_ratio": employment_tenure_ratio,
                "address_stability_ratio": address_stability_ratio,
                "loan_to_income": loan_to_income,
            }
        ]
    )


def classify_risk(prob_default: float) -> tuple[str, str, str]:
    """Map default probability to risk tier, recommended action, and status style."""
    if prob_default < 0.12:
        return "Low Risk", "Standard Review / Approve Path", "success"
    if prob_default < 0.25:
        return "Moderate Risk", "Manual Underwriting Review", "warning"
    return "High Risk", "Elevated Scrutiny / Decline Path", "error"


def predict_default_probability(model, df: pd.DataFrame) -> float:
    """Run model prediction safely with a fallback heuristic if .pkl files are not present."""
    if model is not None:
        try:
            probs = model.predict_proba(df)
            return float(probs[0, 1])
        except Exception as exc:
            st.warning(
                f"Pipeline column mismatch ({exc}). Showing illustrative estimate until feature columns match."
            )

    # Fallback estimate when no local .pkl artifact is present
    lti = float(df["loan_to_income"].iloc[0])
    tenure_ratio = float(df["employment_tenure_ratio"].iloc[0])
    score = np.clip(0.14 + 0.25 * lti - 0.35 * tenure_ratio, 0.01, 0.95)
    return float(score)


st.title("FundScope")
st.caption("Credit Risk Decision-Support Prototype — Default Probability & Risk Tier Assessment")

model, model_label = load_pipeline()
if model_label:
    st.caption(f"Active Model: {model_label} | Dataset Baseline Default Rate: {BASELINE_DEFAULT_RATE:.1%}")
else:
    st.info(
        "No `.pkl` model file found in the working directory yet. Place `rf_pipeline_engineered.pkl` "
        "or `rf_pipeline_baseline.pkl` next to `app.py` to use live model predictions."
    )

preset_name = st.selectbox("Load Sample Borrower Profile", list(PRESETS.keys()))
defaults = PRESETS[preset_name]

with st.form("borrower_assessment_form"):
    col_profile, col_financial = st.columns(2, gap="large")

    with col_profile:
        st.subheader("Borrower & Stability")
        age = st.number_input("Applicant Age (Years)", min_value=18, max_value=100, value=int(defaults["age"]), step=1)
        years_employed = st.number_input(
            "Years in Current Employment",
            min_value=0.0,
            max_value=60.0,
            value=float(defaults["years_employed"]),
            step=0.5,
        )
        years_at_address = st.number_input(
            "Years at Current Address",
            min_value=0.0,
            max_value=60.0,
            value=float(defaults["years_at_address"]),
            step=0.5,
        )

    with col_financial:
        st.subheader("Income & Loan Request")
        annual_income = st.number_input(
            "Annual Gross Income",
            min_value=0.0,
            value=float(defaults["annual_income"]),
            step=1000.0,
        )
        loan_amount = st.number_input(
            "Requested Loan Amount",
            min_value=0.0,
            value=float(defaults["loan_amount"]),
            step=500.0,
        )

    submitted = st.form_submit_button("Evaluate Credit Risk", type="primary")

if submitted or preset_name != "Custom Input":
    raw_inputs = {
        "age": age,
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "years_employed": years_employed,
        "years_at_address": years_at_address,
    }
    features_df = build_feature_frame(raw_inputs)
    prob_default = predict_default_probability(model, features_df)
    tier, action, status_type = classify_risk(prob_default)
    delta_vs_baseline = prob_default - BASELINE_DEFAULT_RATE

    st.divider()
    st.subheader("Assessment Summary")

    k1, k2, k3 = st.columns(3)
    k1.metric(
        label="Estimated Default Probability",
        value=f"{prob_default:.1%}",
        delta=f"{delta_vs_baseline:+.1%} vs. {BASELINE_DEFAULT_RATE:.1%} baseline",
        delta_color="inverse",
    )
    k2.metric(label="Risk Tier", value=tier)
    k3.metric(label="Suggested Next Step", value=action)

    message = f"**{tier}** — {action} (estimated default probability: **{prob_default:.1%}**)."
    if status_type == "success":
        st.success(message)
    elif status_type == "warning":
        st.warning(message)
    else:
        st.error(message)

    with st.expander("Inspect Engineered Ratios & Model Input Row"):
        st.dataframe(features_df, use_container_width=True)

st.subheader("📋 Applicant Information Form")
with st.form("credit_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        income = st.number_input("Annual Income ($)", min_value=1000, max_value=10000000, value=50000, step=1000)
        age = st.number_input("Applicant Age", min_value=18, max_value=100, value=30, step=1)
        experience = st.number_input("Total Professional Experience (Years)", min_value=0, max_value=50, value=5, step=1)
        current_job_yrs = st.number_input("Years at Current Job", min_value=0, max_value=30, value=2, step=1)
        current_house_yrs = st.number_input("Years in Current House", min_value=10, max_value=14, value=12, step=1)
        
    with col2:
        married_single = st.selectbox("Marital Status", ["single", "married"])
        house_ownership = st.selectbox("Housing Status", ["rented", "owned", "norent_noowned"])
        car_ownership = st.selectbox("Car Ownership", ["no", "yes"])
        profession = st.selectbox("Profession", ['Mechanical_engineer', 'Software_Developer', 'Technical_writer', 'Civil_servant', 'Physician', 'Other'])
        city = st.text_input("City (e.g. Rewa, Parbhani, New_Delhi)", "Rewa")
        state = st.text_input("State (e.g. Madhya_Pradesh, Maharashtra, Delhi)", "Madhya_Pradesh")
        
    submit = st.form_submit_button("Run Risk Assessment")

if submit:
    input_data = pd.DataFrame([{
        'Income': income,
        'Age': age,
        'Experience': experience,
        'Married/Single': married_single,
        'House_Ownership': house_ownership,
        'Car_Ownership': car_ownership,
        'Profession': profession,
        'CITY': city,
        'STATE': state,
        'CURRENT_JOB_YRS': current_job_yrs,
        'CURRENT_HOUSE_YRS': float(current_house_yrs)
    }])
    
    try:
        input_data['Income_per_Tenure'] = input_data['Income'] / (input_data['CURRENT_JOB_YRS'] + 1)
        adjusted_age = input_data['Age'].clip(lower=19)
        input_data['Experience_to_Age_Ratio'] = input_data['Experience'] / (adjusted_age - 18)
        prob = pipeline.predict_proba(input_data)[0][1]
        pred_class = pipeline.predict(input_data)[0]
        
        st.subheader("📊 Risk Analysis Report")
        col_left, col_right = st.columns([1, 2])
        
        with col_left:
            st.metric(label="Default Probability", value=f"{prob * 100:.2f}%")
            
        with col_right:
            if prob < 0.35:
                st.success("🟢 LOW RISK: Approved for automated processing.")
            elif prob < 0.65:
                st.warning("🟡 MEDIUM RISK: Manual evaluation recommended.")
            else:
                st.error("🔴 HIGH RISK: Referral to senior credit committee.")
                
        st.write(f"**Decision-Support Context:** Under current class-balanced settings (default baseline ~12.4%), this applicant is assigned a risk factor score of **{prob:.4f}**. Underwriters should cross-reference this score with external local banking history parameters before taking absolute actions.")
        
    except Exception as err:
        st.error(f"An error occurred while evaluating the application: {err}")
