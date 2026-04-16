import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime

# Page Config
st.set_page_config(page_title="FraudGuard AI", layout="wide")

# 1. Load Model & Tools
@st.cache_resource
def load_assets():
    model = joblib.load('fraud_model.pkl')
    encoder = joblib.load('encoder.pkl')
    features = joblib.load('features.pkl')
    return model, encoder, features

try:
    model, encoder, features = load_assets()
except:
    st.error("Please run the training script first to generate .pkl files!")
    st.stop()

# 2. Initialize Transaction History in Session State
if 'history' not in st.session_state:
    st.session_state.history = []

# --- UI LAYOUT ---
st.title("🛡️ Credit Card Fraud Risk Detector")
st.markdown("Enter transaction details to assess the risk level.")

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Transaction Details")
    with st.form("prediction_form"):
        amount = st.number_input("Amount ($)", min_value=0.0, value=100.0)
        hour = st.slider("Transaction Hour (0-23)", 0, 23, 12)
        category = st.selectbox("Merchant Category", encoder.classes_)
        foreign = st.selectbox("Foreign Transaction?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        mismatch = st.selectbox("Location Mismatch?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        trust_score = st.slider("Device Trust Score", 0, 100, 80)
        velocity = st.number_input("Transactions in last 24h", min_value=0, value=1)
        age = st.number_input("Cardholder Age", min_value=18, max_value=100, value=30)
        
        submit = st.form_submit_button("Analyze Risk")

if submit:
    # Prepare Input
    cat_encoded = encoder.transform([category])[0]
    input_data = pd.DataFrame([[amount, hour, cat_encoded, foreign, mismatch, trust_score, velocity, age]], 
                              columns=features)
    
    # Predict Probability
    prob = model.predict_proba(input_data)[0][1]
    
    # Determine Risk Level
    if prob < 0.3:
        risk_lvl, color = "LOW", "green"
    elif prob < 0.7:
        risk_lvl, color = "MODERATE", "orange"
    else:
        risk_lvl, color = "HIGH", "red"
        
    # Show Result
    st.markdown(f"### Risk Result: :{color}[{risk_lvl} RISK]")
    st.progress(prob)
    st.write(f"Fraud Probability: {prob*100:.1f}%")

    # Save to History
    st.session_state.history.append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Amount": amount,
        "Risk_Score": prob,
        "Level": risk_lvl
    })

with col2:
    st.subheader("Transaction History & Trends")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        
        # Plotting the Risk Trend
        fig = px.line(history_df, x="Time", y="Risk_Score", title="Risk Trend Over Time",
                      markers=True, line_shape="spline", color_discrete_sequence=["#FF4B4B"])
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        
        # History Table
        st.dataframe(history_df.tail(5), use_container_width=True)
    else:
        st.info("No transactions analyzed yet. Fill the form to start.")