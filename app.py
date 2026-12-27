import streamlit as st
import pandas as pd
import seaborn as sns
import joblib
import matplotlib.pyplot as plt

# model=joblib.load('knncredit_card_fraud.pkl')
# scaler=joblib.load("scaler.pkl")
# exp_column=joblib.load("columns.pkl")
# df=pd.read_csv('creditcard.csv')
# st.title("FraudCatcher")
# st.markdown(">CREDIT CARD FRAUD MONITORING SYSTEM")

#Pages
dashboard=st.Page("dashboard.py",title="Dashboard",default=True)
upload=st.Page("Transaction Upload.py",title="Transaction Upload")
perform=st.Page("Model Performance.py",title='Performance')
pg=st.navigation([dashboard,upload,perform],position="hidden")

#SideBar
with st.sidebar:
    st.title('Navigation')
    dash=st.button("**DashBoard**",icon=":material/dashboard:",width='stretch')
    if dash:
        st.switch_page(dashboard)
    trans=st.button("**Transaction Upload**",icon=':material/upload:',width='stretch')
    if trans:
        st.switch_page(upload)
    
    model_pred=st.button("**Model Prediction**",icon=':material/online_prediction:',width='stretch')
    if model_pred:
        st.switch_page(perform)

pg.run()

