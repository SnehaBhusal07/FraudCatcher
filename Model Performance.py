import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
@st.cache_data
def get_metrics():
    df=pd.read_csv("creditcard.csv")
    X=df.drop(columns='Class')
    y=df['Class']
    _,X_test,_,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
    model=joblib.load('knncredit_card_fraud.pkl')
    scaler=joblib.load('scaler.pkl')
    y_pred=model.predict(scaler.transform(X_test))
    return (accuracy_score(y_test, y_pred), precision_score(y_test, y_pred),
            recall_score(y_test, y_pred), f1_score(y_test, y_pred),confusion_matrix(y_test,y_pred))

acc,pre,recall,f1,conf=get_metrics()

st.title("Model Performance")
col1,col2=st.columns(2)
col3,col4=st.columns(2)

col1.metric(
    label='Accuracy',
    value=round(acc,4),
    border=True,
)

col2.metric(
    label='F1 Score',
    value=round(f1,2),
    border=True,
)
col3.metric(
    label='Recall',
    value=round(recall,2),
    border=True,
)
col4.metric(
    label='Precision',
    value=round(pre,2),
    border=True,
)
st.subheader('Confusion Matrix')
fig,ax=plt.subplots(figsize=(5,3.5))
sns.heatmap(conf,fmt='d',annot=True,cmap="Greens",ax=ax,xticklabels=['Legitimate','Fraudulent'],yticklabels=['Legitimate','Fraudulent'])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

st.markdown(">Precision: Of all transactions predicted as fraudulent, how many were actually fraudulent? Low precision means more legitimate transactions are incorrectly flagged as fraud.")
st.markdown(">Recall: Of all actual fraudulent transactions, how many did the model successfully identify? Low recall means more fraudulent transactions go undetected.")