import streamlit as st
import pandas as pd
import joblib

model=joblib.load("knncredit_card_fraud.pkl")
scaler=joblib.load("scaler.pkl")
exp_column = joblib.load("columns.pkl")

with st.container(border=True):
    st.subheader("Transaction Upload")
    st.markdown(">Upload a CSV file containing transaction records for fraud analysis.")
    file=st.file_uploader(
        'Upload CSV file',
        type=['csv'],
        label_visibility="collapsed",
    )
    st.caption("CSV files only")

if file:
    df = pd.read_csv(file)

    if "Class" in df.columns:
        st.error("Remove the Class column. It contains actual labels, not prediction features.")
        st.stop()

    missing = [x for x in exp_column if x not in df.columns]

    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()

    X = df[exp_column]

    st.dataframe(df.head())

    if st.button("Predict"):
        if len(df) == 0:
            st.warning("The uploaded CSV contains no transactions.")
            st.stop()

        df_scaled = scaler.transform(X)
        predictions = model.predict(df_scaled)

        result = df.copy()
        result["Prediction"] = predictions

        total_tx = len(result)
        fraud_tx = int((predictions == 1).sum())
        legit_tx = total_tx - fraud_tx
        fraud_pct = (fraud_tx / total_tx) * 100
        col1, col2 = st.columns(2)
        col3, col4 = st.columns(2)
        col1.metric(
            label='Total Transaction',
            value=total_tx,
            border=True
        )
        col2.metric(
            label="Fraudulent Transaction",
            value=fraud_tx,
            border=True,
        )
        col3.metric(
            label="Legitimate Transaction",
            value=legit_tx,
            border=True,
        )
        col4.metric(
            label='Fraud Percentage',
            value=fraud_pct,
            border=True,
            )
        
        st.dataframe(result[result['Prediction']==1])
        st.download_button(
            label='Download Results',
            data=result.to_csv(index=False),
            file_name=("Prediction Result.csv"),
            mime="text/csv",
        )
