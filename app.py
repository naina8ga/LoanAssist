"""
app.py
------
LoanAssist Streamlit app. A loan officer enters applicant details and gets
an instant prediction with confidence and the top factors behind it.

Run with:
    streamlit run app.py
"""

import sys
import joblib
import pandas as pd
import streamlit as st

sys.path.append("src")
from preprocessing import full_pipeline_transform
from mlops_utils import log_prediction, check_drift
from preprocessing import load_raw

st.set_page_config(page_title="LoanAssist", page_icon="💰", layout="centered")

MODEL_PATH = "models/loan_model_latest.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_training_data():
    return load_raw()


bundle = load_model()
model = bundle["model"]
scaler = bundle["scaler"]
uses_scaler = bundle["uses_scaler"]
feature_columns = bundle["feature_columns"]
impute_vals = bundle["impute_vals"]
outlier_bounds = bundle["outlier_bounds"]
version = bundle["version"]

st.title("💰 LoanAssist")
st.caption("Smart Loan Approval Prediction System — Fundamentals of Computing for Data Science Lab (26B16CS318)")
st.write(
    f"Model in use: **{bundle['model_name']}** (version `{version}`, "
    f"test ROC-AUC = {bundle['metrics']['roc_auc']:.3f}). "
    "This tool assists — not replaces — human review of loan applications."
)

with st.form("applicant_form"):
    st.subheader("Applicant Details")
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    with c2:
        applicant_income = st.number_input("Applicant Monthly Income", min_value=0, value=4500, step=100)
        coapplicant_income = st.number_input("Co-applicant Monthly Income", min_value=0, value=0, step=100)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1, value=120, step=5)
        loan_term = st.selectbox("Loan Term (days)", [360, 180, 240, 120, 60], index=0)
        credit_history = st.selectbox("Credit History", ["Good (1)", "Poor / None (0)"])

    submitted = st.form_submit_button("Predict Loan Approval")

if submitted:
    input_dict = {
        "Gender": gender, "Married": married, "Dependents": dependents,
        "Education": education, "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
        "Credit_History": 1.0 if credit_history.startswith("Good") else 0.0,
        "Property_Area": property_area,
    }
    input_df = pd.DataFrame([input_dict])

    artifacts = {
        "impute_vals": impute_vals,
        "outlier_bounds": outlier_bounds,
        "feature_columns": feature_columns,
    }
    X_new = full_pipeline_transform(input_df, artifacts)
    X_eval = scaler.transform(X_new) if uses_scaler else X_new

    pred = model.predict(X_eval)[0]
    proba = model.predict_proba(X_eval)[0][1]
    decision = "✅ Approved" if pred == 1 else "❌ Not Approved"
    confidence = proba if pred == 1 else 1 - proba

    st.subheader("Prediction")
    if pred == 1:
        st.success(f"{decision}  —  confidence {confidence:.0%}")
    else:
        st.error(f"{decision}  —  confidence {confidence:.0%}")

    if hasattr(model, "feature_importances_"):
        top_feats = pd.Series(model.feature_importances_, index=X_new.columns).sort_values(ascending=False).head(5)
        st.write("**Top factors this model generally weighs most:**")
        st.bar_chart(top_feats)

    log_row = log_prediction(input_dict, decision, confidence, version)
    st.caption("This prediction was logged for monitoring and future retraining decisions.")

with st.expander("⚙️ MLOps: monitoring & drift status"):
    train_df = load_training_data()
    drift_report = check_drift(train_df, feature="ApplicantIncome")
    st.json(drift_report)
    st.caption(
        "Compares the income distribution of live predictions logged above against "
        "the training data using a Kolmogorov–Smirnov test, to flag when the model "
        "may need retraining on newer data."
    )

st.markdown("---")
st.caption(
    "⚠️ This is a decision-support tool trained on historical data and may reflect "
    "biases present in that data. It should assist, not replace, human loan-officer review."
)
