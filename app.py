import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="FundScope", page_icon="🏦", layout="centered")

LOW_RISK_THRESHOLD = 0.35
HIGH_RISK_THRESHOLD = 0.65
THRESHOLD_DISCLAIMER = (
    "Thresholds (0.35 / 0.65) are illustrative assumptions based on exploratory "
    "precision-recall inspection and class-weighted model behavior—not calibrated "
    "probabilities of default or validated financial-loss/regulatory policy."
)

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 50% 0%, rgba(16, 185, 129, 0.12), transparent 45%),
                linear-gradient(180deg, #0B1220 0%, #0F172A 100%);
            color: #F8FAFC;
        }
        .eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #34D399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(52, 211, 153, 0.28);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .lead-copy {
            color: #94A3B8;
            font-size: 0.98rem;
            line-height: 1.55;
            margin-bottom: 1.25rem;
        }
        div[data-testid="stForm"] {
            background: rgba(17, 28, 51, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 1.5rem 1.6rem;
            box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.9), rgba(15, 23, 42, 0.95));
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1rem 1.15rem;
        }
        div[data-testid="stMetricLabel"] > div {
            color: #94A3B8;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        div[data-testid="stMetricValue"] > div {
            color: #F8FAFC;
            font-size: 1.85rem;
            font-weight: 800;
        }
        .stButton > button, div[data-testid="stFormSubmitButton"] > button {
            width: 100%;
            background: linear-gradient(135deg, #10B981 0%, #059669 100%);
            color: #06281E;
            font-weight: 800;
            letter-spacing: 0.02em;
            border: none;
            border-radius: 12px;
            padding: 0.72rem 1.25rem;
            box-shadow: 0 10px 24px rgba(16, 185, 129, 0.25);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 28px rgba(16, 185, 129, 0.36);
            color: #041C14;
        }
        .risk-meter-wrap {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin: 0.85rem 0 1rem 0;
        }
        .risk-track {
            width: 100%;
            height: 10px;
            background: rgba(148, 163, 184, 0.18);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.5rem;
        }
        .risk-fill {
            height: 100%;
            border-radius: 999px;
        }
        .context-card {
            background: rgba(17, 28, 51, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 4px solid #38BDF8;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            color: #CBD5E1;
            font-size: 0.92rem;
            line-height: 1.55;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">Random Forest Decision Support</div>', unsafe_allow_html=True)
st.title("🏦 FundScope")
st.markdown(
    '<p class="lead-copy">Assists loan officers in evaluating borrower default risk with automated '
    "Random Forest probability scoring, illustrative risk band guidance, and underwriting context.</p>",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline():
    try:
        return joblib.load("rf_pipeline_engineered.pkl")
    except Exception:
        st.warning("Engineered RF pipeline not found. Falling back to Baseline RF pipeline.")
        return joblib.load("rf_pipeline_baseline.pkl")


def build_pipeline_input(
    income: int,
    age: int,
    experience: int,
    married_single: str,
    house_ownership: str,
    car_ownership: str,
    profession: str,
    city: str,
    state: str,
    current_job_yrs: int,
    current_house_yrs: int,
) -> pd.DataFrame:
    df = pd.DataFrame(
        [
            {
                "Income": income,
                "Age": age,
                "Experience": experience,
                "Married/Single": married_single,
                "House_Ownership": house_ownership,
                "Car_Ownership": car_ownership,
                "Profession": profession,
                "CITY": city,
                "STATE": state,
                "CURRENT_JOB_YRS": current_job_yrs,
                "CURRENT_HOUSE_YRS": float(current_house_yrs),
            }
        ]
    )
    df["Income_per_Tenure"] = df["Income"] / (df["CURRENT_JOB_YRS"] + 1)
    adjusted_age = df["Age"].clip(lower=19)
    df["Experience_to_Age_Ratio"] = df["Experience"] / (adjusted_age - 18)

    expected_cols = [
        "Income",
        "Age",
        "Experience",
        "Married/Single",
        "House_Ownership",
        "Car_Ownership",
        "Profession",
        "CITY",
        "STATE",
        "CURRENT_JOB_YRS",
        "CURRENT_HOUSE_YRS",
        "Income_per_Tenure",
        "Experience_to_Age_Ratio",
    ]
    return df[expected_cols]


pipeline = load_pipeline()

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
        profession = st.selectbox(
            "Profession",
            [
                "Mechanical_engineer",
                "Software_Developer",
                "Technical_writer",
                "Civil_servant",
                "Physician",
                "Other",
            ],
        )
        city = st.text_input("City (e.g. Rewa, Parbhani, New_Delhi)", "Rewa")
        state = st.text_input("State (e.g. Madhya_Pradesh, Maharashtra, Delhi)", "Madhya_Pradesh")

    submit = st.form_submit_button("Run Risk Assessment")

if submit:
    input_data = build_pipeline_input(
        income=income,
        age=age,
        experience=experience,
        married_single=married_single,
        house_ownership=house_ownership,
        car_ownership=car_ownership,
        profession=profession,
        city=city,
        state=state,
        current_job_yrs=current_job_yrs,
        current_house_yrs=current_house_yrs,
    )

    try:
        prob = float(pipeline.predict_proba(input_data)[0][1])
        pred_class = pipeline.predict(input_data)[0]
        pct_width = max(min(prob * 100.0, 100.0), 2.0)

        if prob < LOW_RISK_THRESHOLD:
            bar_color = "#10B981"
            tier_text = "Low Risk (Illustrative)"
        elif prob < HIGH_RISK_THRESHOLD:
            bar_color = "#F59E0B"
            tier_text = "Medium Risk (Illustrative)"
        else:
            bar_color = "#F43F5E"
            tier_text = "High Risk (Illustrative)"

        st.subheader("📊 Risk Analysis Report")
        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.metric(label="Default Probability", value=f"{prob * 100:.2f}%")

        with col_right:
            if prob < LOW_RISK_THRESHOLD:
                st.success(f"🟢 LOW RISK (< {LOW_RISK_THRESHOLD:.0%}): Standard triage; confirm with human review.")
            elif prob < HIGH_RISK_THRESHOLD:
                st.warning(f"🟡 MEDIUM RISK ({LOW_RISK_THRESHOLD:.0%}–{HIGH_RISK_THRESHOLD:.0%}): Manual evaluation recommended.")
            else:
                st.error(f"🔴 HIGH RISK (>= {HIGH_RISK_THRESHOLD:.0%}): Referral to senior credit committee.")

        st.markdown(
            f"""
            <div class="risk-meter-wrap">
                <div style="display:flex;justify-content:space-between;font-size:0.85rem;color:#CBD5E1;">
                    <span>Risk Intensity · <strong>{tier_text}</strong></span>
                    <span><strong>{prob * 100:.2f}%</strong></span>
                </div>
                <div class="risk-track">
                    <div class="risk-fill" style="width:{pct_width:.1f}%;background:{bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="context-card">
                <strong>Decision-Support Context:</strong> Under current class-balanced settings (default baseline ~12.4%),
                this applicant is assigned a risk factor score of <strong>{prob:.4f}</strong> (predicted class: <strong>{pred_class}</strong>).
                Underwriters should cross-reference this score with external local banking history parameters before taking absolute actions.<br><br>
                <strong>Threshold Basis &amp; Limitation:</strong> {THRESHOLD_DISCLAIMER}
            </div>
            """,
            unsafe_allow_html=True,
        )

    except Exception as err:
        st.error(f"An error occurred while evaluating the application: {err}")
