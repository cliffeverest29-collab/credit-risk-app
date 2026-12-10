import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="FundScope", page_icon="🏦", layout="centered")

# --- Color & Interface Styling ---
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #F4F7FB 0%, #EEF3F9 100%);
            color: #0F172A;
        }
        div[data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE5F0;
            border-radius: 14px;
            padding: 1.5rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE5F0;
            border-left: 5px solid #0F4C81;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] > div {
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] > div {
            color: #0F4C81;
            font-weight: 700;
        }
        .stButton > button, div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(90deg, #0F4C81 0%, #1D6FA5 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.2rem;
            font-weight: 600;
        }
        .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(90deg, #0B3A63 0%, #165B88 100%);
            color: #FFFFFF;
        }
        .context-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE5F0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-top: 0.75rem;
            color: #334155;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏦 FundScope")
st.write("""
This prototype application assists loan officers in analyzing applicant default risks.
It utilizes a trained **Random Forest** pipeline to provide automated predictions, risk category explanations,
and key recommendations.
""")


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

        st.markdown(
            f"""
            <div class="context-card">
                <strong>Decision-Support Context:</strong> Under current class-balanced settings (default baseline ~12.4%),
                this applicant is assigned a risk factor score of <strong>{prob:.4f}</strong> (predicted class: <strong>{pred_class}</strong>).
                Underwriters should cross-reference this score with external local banking history parameters before taking absolute actions.
            </div>
            """,
            unsafe_allow_html=True,
        )

    except Exception as err:
        st.error(f"An error occurred while evaluating the application: {err}")
