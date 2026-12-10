from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="FundScope Underwriting Desk",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASELINE_DEFAULT_RATE = 0.124
ENGINEERED_MODEL_PATH = Path("rf_pipeline_engineered.pkl")
BASELINE_MODEL_PATH = Path("rf_pipeline_baseline.pkl")

PROFILES = {
    "Custom Borrower": {
        "age": 35,
        "annual_income": 68000.0,
        "loan_amount": 19000.0,
        "years_employed": 6.5,
        "years_at_address": 4.0,
    },
    "Prime / Low Risk": {
        "age": 44,
        "annual_income": 105000.0,
        "loan_amount": 14000.0,
        "years_employed": 14.0,
        "years_at_address": 9.0,
    },
    "Borderline / Manual Review": {
        "age": 30,
        "annual_income": 50000.0,
        "loan_amount": 24000.0,
        "years_employed": 3.0,
        "years_at_address": 2.0,
    },
    "Elevated Risk": {
        "age": 23,
        "annual_income": 30000.0,
        "loan_amount": 29000.0,
        "years_employed": 0.8,
        "years_at_address": 0.5,
    },
}


@st.cache_resource
def load_pipeline():
    if ENGINEERED_MODEL_PATH.exists():
        return joblib.load(ENGINEERED_MODEL_PATH), "rf_pipeline_engineered.pkl"
    if BASELINE_MODEL_PATH.exists():
        return joblib.load(BASELINE_MODEL_PATH), "rf_pipeline_baseline.pkl"
    return None, None


def compute_features(inputs: dict) -> pd.DataFrame:
    safe_age = max(float(inputs["age"]), 18.0)
    safe_income = max(float(inputs["annual_income"]), 1.0)
    return pd.DataFrame(
        [
            {
                **inputs,
                "tenure_to_age_ratio": round(float(inputs["years_employed"]) / safe_age, 4),
                "residence_to_age_ratio": round(float(inputs["years_at_address"]) / safe_age, 4),
                "loan_to_income_ratio": round(float(inputs["loan_amount"]) / safe_income, 4),
            }
        ]
    )


def score_applicant(model, df: pd.DataFrame) -> float:
    if model is not None:
        try:
            return float(model.predict_proba(df)[0, 1])
        except Exception as err:
            st.toast(f"Using fallback score ({err})", icon="⚠️")

    lti = float(df["loan_to_income_ratio"].iloc[0])
    tenure = float(df["tenure_to_age_ratio"].iloc[0])
    return float(np.clip(0.13 + 0.28 * lti - 0.32 * tenure, 0.01, 0.95))


def get_decision_band(prob: float) -> tuple[str, str, str]:
    if prob < 0.12:
        return "TIER 1 · LOW RISK", "Approve — Standard Terms", "success"
    if prob < 0.25:
        return "TIER 2 · MODERATE RISK", "Refer — Credit Officer Review", "warning"
    return "TIER 3 · HIGH RISK", "Hold / Decline — High Default Risk", "error"


def plot_ratio_profile(df: pd.DataFrame):
    row = df.iloc[0]
    labels = ["Loan / Income", "Tenure / Age", "Residence / Age"]
    values = [
        float(row["loan_to_income_ratio"]),
        float(row["tenure_to_age_ratio"]),
        float(row["residence_to_age_ratio"]),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bars = ax.barh(labels, values, height=0.48)
    ax.set_xlim(0, max(max(values) * 1.25, 0.5))
    ax.set_xlabel("Ratio Value")
    ax.set_title("Engineered Applicant Ratios", fontsize=11, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values):
        ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)

    plt.tight_layout()
    return fig


model, active_artifact = load_pipeline()

# --- Sidebar: Borrower Input Dock ---
with st.sidebar:
    st.header("Applicant Inputs")
    selected_profile = st.selectbox("Preset Scenario", list(PROFILES.keys()))
    base = PROFILES[selected_profile]

    with st.form("sidebar_applicant_form"):
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(base["age"]), step=1)
        annual_income = st.number_input(
            "Annual Income", min_value=0.0, value=float(base["annual_income"]), step=1000.0
        )
        loan_amount = st.number_input(
            "Loan Amount", min_value=0.0, value=float(base["loan_amount"]), step=500.0
        )
        years_employed = st.number_input(
            "Years Employed", min_value=0.0, max_value=60.0, value=float(base["years_employed"]), step=0.5
        )
        years_at_address = st.number_input(
            "Years at Address", min_value=0.0, max_value=60.0, value=float(base["years_at_address"]), step=0.5
        )
        run_eval = st.form_submit_button("Run Assessment", type="primary", use_container_width=True)

    st.caption(
        f"Pipeline: `{active_artifact}`" if active_artifact else "Pipeline: Fallback heuristic (no `.pkl` found)"
    )

current_inputs = {
    "age": age,
    "annual_income": annual_income,
    "loan_amount": loan_amount,
    "years_employed": years_employed,
    "years_at_address": years_at_address,
}
features_df = compute_features(current_inputs)
prob_default = score_applicant(model, features_df)
tier_label, recommendation, banner_kind = get_decision_band(prob_default)

# --- Main Workspace Header & Top Ribbon ---
st.title("FundScope · Underwriting Workbench")

r1, r2, r3, r4 = st.columns(4)
r1.metric("Default Probability", f"{prob_default:.1%}", delta=f"{prob_default - BASELINE_DEFAULT_RATE:+.1%}", delta_color="inverse")
r2.metric("Risk Band", tier_label)
r3.metric("Disposition", recommendation)
r4.metric("Portfolio Baseline", f"{BASELINE_DEFAULT_RATE:.1%}")

st.divider()

# --- Multi-Tab Workspace ---
tab_overview, tab_ratios, tab_whatif = st.tabs(
    ["Decision Overview", "Ratios & Model Payload", "What-If Loan Simulator"]
)

with tab_overview:
    summary_text = f"**{tier_label}** — {recommendation} at **{prob_default:.1%}** estimated default probability."
    if banner_kind == "success":
        st.success(summary_text)
    elif banner_kind == "warning":
        st.warning(summary_text)
    else:
        st.error(summary_text)

    left_col, right_col = st.columns([1.2, 1], gap="large")
    with left_col:
        st.pyplot(plot_ratio_profile(features_df), use_container_width=True)
    with right_col:
        st.subheader("Underwriting Notes")
        st.markdown(
            f"- **Loan-to-Income Ratio:** `{features_df['loan_to_income_ratio'].iloc[0]:.2f}x`\n"
            f"- **Tenure-to-Age Ratio:** `{features_df['tenure_to_age_ratio'].iloc[0]:.2f}`\n"
            f"- **Residence-to-Age Ratio:** `{features_df['residence_to_age_ratio'].iloc[0]:.2f}`\n"
            f"- **Decision Support Only:** Combine model output with income verification and collateral checks."
        )

with tab_ratios:
    st.subheader("Computed Feature Row Sent to Pipeline")
    st.dataframe(features_df, use_container_width=True, hide_index=True)

with tab_whatif:
    st.subheader("Test a Smaller Loan or Higher Income")
    sim_loan = st.slider(
        "Simulated Loan Amount",
        min_value=0.0,
        max_value=max(float(loan_amount) * 1.5, 50000.0),
        value=float(loan_amount),
        step=500.0,
    )
    sim_inputs = {**current_inputs, "loan_amount": sim_loan}
    sim_df = compute_features(sim_inputs)
    sim_prob = score_applicant(model, sim_df)
    sim_tier, _, _ = get_decision_band(sim_prob)

    c_a, c_b = st.columns(2)
    c_a.metric("Simulated Default Probability", f"{sim_prob:.1%}", delta=f"{sim_prob - prob_default:+.1%}", delta_color="inverse")
    c_b.metric("Simulated Risk Band", sim_tier)
