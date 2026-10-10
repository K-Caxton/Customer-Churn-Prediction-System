
import streamlit as st
import pandas as pd
import joblib
import sys

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"

# Import preprocessing function
sys.path.append(str(BASE_DIR / "src"))
from preprocessing import preprocess_customer



# Load saved model and training columns
model = joblib.load(MODEL_PATH)
model_columns = joblib.load(COLUMNS_PATH)

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction System")
st.write("Enter customer details to predict the likelihood of churn.")

# Customer details
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=840.0)

gender = st.selectbox("Gender", ["Female", "Male"])
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

phone_service = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox(
    "Multiple Lines", ["No", "Yes", "No phone service"]
)

internet_service = st.selectbox(
    "Internet Service", ["DSL", "Fiber optic", "No"]
)
online_security = st.selectbox(
    "Online Security", ["Yes", "No", "No internet service"]
)
online_backup = st.selectbox(
    "Online Backup", ["Yes", "No", "No internet service"]
)
device_protection = st.selectbox(
    "Device Protection", ["Yes", "No", "No internet service"]
)
tech_support = st.selectbox(
    "Tech Support", ["Yes", "No", "No internet service"]
)
streaming_tv = st.selectbox(
    "Streaming TV", ["Yes", "No", "No internet service"]
)
streaming_movies = st.selectbox(
    "Streaming Movies", ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract", ["Month-to-month", "One year", "Two year"]
)
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

# Predict churn
if st.button("Predict Churn"):
    customer = pd.DataFrame([{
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

    # Match the training encoding
    customer_encoded = preprocess_customer(
    customer,
    model_columns
        )

    probability = model.predict_proba(customer_encoded)[0, 1]

    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{probability:.1%}")

    if probability >= 0.5:
        st.warning("The model predicts that this customer may churn.")
    else:
        st.success("The model predicts that this customer is unlikely to churn.")
