import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Paisabazaar Credit Score Prediction Dashboard",
    page_icon="💳",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "credit_score_prediction_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "dataset-2.csv")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, low_memory=False)


model = load_model()
df = load_data()

st.title("💳 Paisabazaar Credit Score Prediction Dashboard")
st.markdown(
    "Interactive ML dashboard powered by **Random Forest (Tuned)** "
    "(`Weighted F1: 70.17%`, `Accuracy: 69.83%` on 20,000 held-out test records across 2,500 unseen customers)."
)

tab1, tab2, tab3 = st.tabs(
    ["🔮 Live Credit Score Predictor", "📊 EDA & Dataset Explorer", "🏆 Model Performance & Explainability"]
)

with tab1:
    st.subheader("Enter Customer Financial Profile")
    col1, col2, col3 = st.columns(3)

    with col1:
        month = st.slider("Month", 1, 8, 4)
        age = st.slider("Age", 18, 70, 32)
        occupation = st.selectbox("Occupation", sorted(df["Occupation"].unique()))
        annual_income = st.number_input("Annual Income ($)", min_value=1000.0, max_value=500000.0, value=55000.0, step=1000.0)
        monthly_salary = st.number_input("Monthly In-hand Salary ($)", min_value=100.0, max_value=50000.0, value=4200.0, step=100.0)
        num_bank_accounts = st.slider("Number of Bank Accounts", 0, 15, 3)
        num_credit_card = st.slider("Number of Credit Cards", 0, 15, 4)

    with col2:
        interest_rate = st.slider("Interest Rate (%)", 1, 40, 12)
        num_of_loan = st.slider("Number of Loans", 0, 15, 2)
        loan_types_count = st.slider("Distinct Loan Types Count", 0, 10, 2)
        delay_from_due_date = st.slider("Average Delay from Due Date (days)", 0, 65, 10)
        num_delayed_payment = st.slider("Number of Delayed Payments", 0, 30, 5)
        changed_credit_limit = st.number_input("Changed Credit Limit (%)", min_value=0.0, max_value=40.0, value=10.5, step=0.5)
        num_credit_inquiries = st.slider("Number of Credit Inquiries", 0, 20, 3)

    with col3:
        credit_mix = st.selectbox("Credit Mix", ["Good", "Standard", "Bad"])
        outstanding_debt = st.number_input("Outstanding Debt ($)", min_value=0.0, max_value=10000.0, value=1200.0, step=50.0)
        credit_utilization = st.slider("Credit Utilization Ratio (%)", 15.0, 55.0, 30.0, step=0.5)
        credit_history_age = st.slider("Credit History Age (months)", 1, 450, 180)
        payment_min_amount = st.selectbox("Payment of Minimum Amount", ["No", "Yes", "NM"])
        total_emi = st.number_input("Total EMI per Month ($)", min_value=0.0, max_value=5000.0, value=150.0, step=10.0)
        amount_invested = st.number_input("Amount Invested Monthly ($)", min_value=0.0, max_value=5000.0, value=200.0, step=10.0)
        payment_behaviour = st.selectbox("Payment Behaviour", sorted(df["Payment_Behaviour"].unique()))
        monthly_balance = st.number_input("Monthly Balance ($)", min_value=0.0, max_value=2000.0, value=350.0, step=10.0)

    # Compute engineered features identically to training pipeline
    debt_to_income = outstanding_debt / (annual_income + 1.0)
    emi_to_salary = total_emi / (monthly_salary + 1.0)

    if st.button("Predict Credit Score", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "Month": month,
            "Age": age,
            "Occupation": occupation,
            "Annual_Income": annual_income,
            "Monthly_Inhand_Salary": monthly_salary,
            "Num_Bank_Accounts": num_bank_accounts,
            "Num_Credit_Card": num_credit_card,
            "Interest_Rate": interest_rate,
            "Num_of_Loan": num_of_loan,
            "Delay_from_due_date": delay_from_due_date,
            "Num_of_Delayed_Payment": num_delayed_payment,
            "Changed_Credit_Limit": changed_credit_limit,
            "Num_Credit_Inquiries": num_credit_inquiries,
            "Credit_Mix": credit_mix,
            "Outstanding_Debt": outstanding_debt,
            "Credit_Utilization_Ratio": credit_utilization,
            "Credit_History_Age": credit_history_age,
            "Payment_of_Min_Amount": payment_min_amount,
            "Total_EMI_per_month": total_emi,
            "Amount_invested_monthly": amount_invested,
            "Payment_Behaviour": payment_behaviour,
            "Monthly_Balance": monthly_balance,
            "Debt_to_Income_Ratio": debt_to_income,
            "EMI_to_Salary_Ratio": emi_to_salary,
            "Loan_Types_Count": loan_types_count,
        }])

        pred = model.predict(input_df)[0]
        probs = model.predict_proba(input_df)[0]
        classes = model.classes_

        color_map = {"Good": "green", "Standard": "orange", "Poor": "red"}
        st.markdown(f"### Predicted Credit Score: :{color_map.get(pred, 'blue')}[**{pred}**]")

        prob_df = pd.DataFrame({"Credit Score": classes, "Probability (%)": probs * 100}).sort_values(
            "Probability (%)", ascending=False
        )
        st.bar_chart(prob_df.set_index("Credit Score"))

with tab2:
    st.subheader("Dataset Overview (`dataset-2.csv`)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", f"{len(df):,}")
    m2.metric("Unique Customers", f"{df['Customer_ID'].nunique():,}")
    m3.metric("Features", f"{df.shape[1]}")
    m4.metric("Missing Values", f"{df.isnull().sum().sum()}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Credit Score Distribution**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="Credit_Score", order=["Good", "Standard", "Poor"], palette="viridis", ax=ax)
        ax.set_ylabel("Records")
        st.pyplot(fig)
    with c2:
        st.markdown("**Outstanding Debt by Credit Score**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="Credit_Score", y="Outstanding_Debt", order=["Good", "Standard", "Poor"], palette="viridis", ax=ax)
        st.pyplot(fig)

with tab3:
    st.subheader("Model Comparison (Held-Out Test Set: 20,000 Records)")
    cmp_df = pd.DataFrame({
        "Model": ["Random Forest (Tuned)", "Logistic Regression (Tuned)", "Decision Tree (Tuned)"],
        "Accuracy (%)": [69.83, 66.52, 66.41],
        "Precision (%)": [72.09, 70.07, 70.96],
        "Recall (%)": [69.83, 66.52, 66.41],
        "Weighted F1-Score (%)": [70.17, 66.90, 66.60],
    })
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    st.subheader("Top 10 Most Important Features (Permutation Importance)")
    imp_df = pd.DataFrame({
        "Feature": [
            "Credit_Mix", "Delay_from_due_date", "Outstanding_Debt", "Interest_Rate",
            "Changed_Credit_Limit", "Num_Credit_Card", "Num_Bank_Accounts",
            "Credit_History_Age", "Loan_Types_Count", "EMI_to_Salary_Ratio"
        ],
        "Importance": [0.104381, 0.031149, 0.029790, 0.027114, 0.015204, 0.012488, 0.009565, 0.008587, 0.007060, 0.007028],
    })
    st.bar_chart(imp_df.set_index("Feature"))
