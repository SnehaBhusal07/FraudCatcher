import streamlit as st
import pandas as pd
import seaborn as sns
import joblib
import matplotlib.pyplot as plt

model=joblib.load('knncredit_card_fraud.pkl')
scaler=joblib.load("scaler.pkl")
exp_column=joblib.load("columns.pkl")
df=pd.read_csv('creditcard.csv')
st.title("FraudCatcher")
st.markdown(">CREDIT CARD FRAUD MONITORING SYSTEM")

col1,col2,col3=st.columns(3)
col1.metric(
    label='Total Transaction',
    value=df['Class'].count(),
    #delta="12%",
    border=True,   
)
col2.metric(
    label='Fraud Detected',
    value=len(df[df['Class']==1]),
    border=True,
)
col3.metric(
    label='Legitimate Transaction',
    value=len(df[df['Class']==0]),
    border=True,
)

counts=df['Class'].value_counts().tolist()

fig,ax=plt.subplots(figsize=(6,3.5))
sns.countplot(
    data= df,
    x='Class',
    hue='Class',
    palette=["#2A6F7B", "#E06D53"],
    ax=ax,
)
ax.set_title("Transaction Class Distribution")
ax.set_yscale('log')
ax.set_xticks([0,1],['Legitimate Transaction','Fraudulent Transaction'])
with st.container(border=True):
    st.pyplot(fig)
st.markdown('>The Dataset is highly imabalanced as fradulent transaction occurs very less compared to legitimate trasaction.So there is imbalance in number count of both transaction. This imbalance makes fraud detection challenging because a model may acheive high accuracy while failing to identify fraudulent transaction')