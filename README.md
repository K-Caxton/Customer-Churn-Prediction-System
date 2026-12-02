import streamlit as st
import pandas as pd
import joblib
import sys
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Subtle custom CSS for cleaner cards and metric styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #6c757d;
        margin-bottom: 1.5rem;
    }
    .insight-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: rgba(128, 128, 128, 0.08);
        border-left: 4px solid #4F8BF9;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Load Model & Preprocessing Pipeline (Cached for Speed)
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"

sys.path.append(str(BASE_DIR / "src"))
from preprocessing import preprocess_customer

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    columns = joblib.load(COLUMNS_PATH)
    return model, columns

model, model_columns = load_artifacts()

# -----------------------------------------------------------------------------
# 3. Sidebar: Project Overview & Model Benchmarks
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=60)
    st.title("About the System")
    st.markdown(
        """
        This interactive tool uses a tuned **Logistic Regression** classifier 
        trained on the Telco Customer Churn dataset to estimate customer attrition risk.
        """
    )
    
    st.divider()
    st.subheader("📈 Model Performance")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("ROC-AUC", "0.833")
    col_m2.metric("Accuracy", "79.8%")
    
    col_m3, col_m4 = st.columns(2)
    col_m3.metric("Precision", "65.0%")
    col_m4.metric("F1-Score", "0.58")

    st.divider()
    st.caption(
        "**Developed by:** Caxton Kiptoo  \n"
        "*BSc. Statistics & Data Science*  \n"
        "*Strathmore University*"
    )
    st.info(
        "**Disclaimer:** Predictions are statistical estimates and should be used "
        "alongside domain judgment."
    )

# -----------------------------------------------------------------------------
# 4. Main Header & Description
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">📡 Customer Churn Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">'
    'Configure a customer profile below to evaluate retention risk, uncover key churn drivers, '
    'and generate targeted retention recommendations.'
    '</div>',
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# 5. Two-Column Layout: Inputs (Left) vs. Results Dashboard (Right)
# -----------------------------------------------------------------------------
input_col, result_col = st.columns([1.3, 1], gap="large")

with input_col:
    st.subheader("📋 Customer Profile")
    
    tab_account, tab_services, tab_demo = st.tabs([
        "💳 Account & Billing", 
        "🌐 Subscribed Services", 
        "👤 Demographics"
    ])

    # --- TAB 1: Account & Billing ---
    with tab_account:
        c1, c2 = st.columns(2)
        with c1:
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12, help="Number of months the customer has stayed with the company.")
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.radio("Paperless Billing", ["Yes", "No"], horizontal=True)
        with c2:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            # Auto-suggest total charges based on tenure * monthly_charges
            suggested_total = float(tenure * monthly_charges)
            total_charges = st.number_input(
                "Total Charges ($)", 
                min_value=0.0, 
                value=suggested_total, 
                step=10.0,
                help="Defaults to Tenure × Monthly Charges, but can be adjusted manually."
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

    # --- TAB 2: Subscribed Services ---
    with tab_services:
        s1, s2 = st.columns(2)
        with s1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            if phone_service == "No":
                multiple_lines = "No phone service"
                st.selectbox("Multiple Lines", ["No phone service"], disabled=True)
            else:
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])

            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

        with s2:
            no_internet = (internet_service == "No")
            internet_opts = ["No internet service"] if no_internet else ["No", "Yes"]
            
            online_security = st.selectbox("Online Security", internet_opts, disabled=no_internet)
            online_backup = st.selectbox("Online Backup", internet_opts, disabled=no_internet)
            device_protection = st.selectbox("Device Protection", internet_opts, disabled=no_internet)

        st.markdown("##### Add-on Support & Entertainment")
        s3, s4, s5 = st.columns(3)
        with s3:
            tech_support = st.selectbox("Tech Support", internet_opts, disabled=no_internet)
        with s4:
            streaming_tv = st.selectbox("Streaming TV", internet_opts, disabled=no_internet)
        with s5:
            streaming_movies = st.selectbox("Streaming Movies", internet_opts, disabled=no_internet)

    # --- TAB 3: Demographics ---
    with tab_demo:
        d1, d2 = st.columns(2)
        with d1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
            senior_citizen = 1 if senior_label == "Yes" else 0
        with d2:
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])

    st.markdown("---")
    predict_btn = st.button("🔍 Analyze Churn Risk", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# 6. Prediction & Actionable Insights Panel
# -----------------------------------------------------------------------------
with result_col:
    st.subheader("🎯 Risk Assessment")

    # Assemble dataframe matching exact training schema
    customer_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Run prediction automatically on load AND on button click for instant interactivity
    customer_encoded = preprocess_customer(customer_df, model_columns)
    probability = float(model.predict_proba(customer_encoded)[0, 1])

    # Determine Risk Tier
    if probability >= 0.65:
        risk_tier = "High Risk"
        badge_color = "🔴"
    elif probability >= 0.35:
        risk_tier = "Moderate Risk"
        badge_color = "🟠"
    else:
        risk_tier = "Low Risk"
        badge_color = "🟢"

    # Key Metric Display
    m1, m2 = st.columns(2)
    m1.metric("Churn Probability", f"{probability:.1%}")
    m2.metric("Risk Classification", f"{badge_color} {risk_tier}")

    # Visual Gauge Bar
    st.progress(probability)

    # Contextual Status Alert
    if probability >= 0.5:
        st.error(
            f"**Action Needed:** This customer has a **{probability:.1%}** probability of churning. "
            "Proactive retention outreach is recommended."
        )
    else:
        st.success(
            f"**Stable Profile:** This customer is likely to stay (**{1 - probability:.1%}** retention likelihood)."
        )

    # Dynamic Rule-Based Risk Factor Highlights (Domain Intelligence)
    risk_factors = []
    if contract == "Month-to-month":
        risk_factors.append("• **Month-to-month contract** carries significantly higher churn mobility.")
    if tenure < 12:
        risk_factors.append(f"• **Short tenure ({tenure} mos):** Early-lifecycle customers are more likely to leave.")
    if internet_service == "Fiber optic" and tech_support == "No":
        risk_factors.append("• **Fiber optic without Tech Support** often correlates with higher dissatisfaction.")
    if payment_method == "Electronic check":
        risk_factors.append("• **Electronic check** users historically show higher churn than auto-pay customers.")
    if monthly_charges > 85:
        risk_factors.append(f"• **High monthly bill (${monthly_charges:.2f})** increases price sensitivity.")

    with st.expander("🧠 Key Profile Drivers & Retention Ideas", expanded=True):
        if risk_factors:
            st.markdown("**Identified Risk Signals:**")
            for factor in risk_factors:
                st.markdown(factor)
            
            st.markdown("**Suggested Next Steps:**")
            if contract == "Month-to-month":
                st.markdown("- Offer a discounted **1-year contract upgrade** or loyalty bill credit.")
            if internet_service != "No" and (online_security == "No" or tech_support == "No"):
                st.markdown("- Bundle free **Tech Support or Online Security** for 3 months to increase stickiness.")
            if payment_method == "Electronic check":
                st.markdown("- Incentivize switching to **automatic bank/card billing**.")
        else:
            st.markdown("✅ No major structural churn red flags detected in this customer's contract or service setup.")

    # Optional Data Inspection
    with st.expander("📄 View Customer Payload"):
        st.dataframe(customer_df.T.rename(columns={0: "Value"}), use_container_width=True)