import streamlit as st
import pandas as pd
import mlflow.pyfunc

# -----------------------------
# Page Setup
# -----------------------------
st.set_page_config(page_title="Amazon Delivery Time Predictor", layout="centered")
st.title("📦 Amazon Delivery Time Prediction")
st.markdown("This app uses a trained Machine Learning model to predict delivery time based on order details.")

# -----------------------------
# Load Model from MLflow Registry
# -----------------------------
MODEL_NAME = "Random Forest"  # Change if needed
MODEL_STAGE = "None"          # Use "Production" if promoted in MLflow

try:
    model = mlflow.pyfunc.load_model(model_uri=f"models:/{MODEL_NAME}/{MODEL_STAGE}")
    st.success(f"✅ Loaded model: {MODEL_NAME}")
except Exception as e:
    st.error(f"⚠️ Could not load model from MLflow.\n\n{e}")
    st.stop()

# -----------------------------
# User Inputs
# -----------------------------
st.header("Enter Order Details:")

col1, col2 = st.columns(2)
with col1:
    agent_age = st.number_input("Agent Age", min_value=18, max_value=70, value=30)
    agent_rating = st.number_input("Agent Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
    distance_km = st.number_input("Distance (km)", min_value=0.0, value=10.0, step=0.5)
    order_year = st.number_input("Order Year", min_value=2020, max_value=2030, value=2025)
    order_month = st.number_input("Order Month", min_value=1, max_value=12, value=9)

with col2:
    order_day = st.number_input("Order Day", min_value=1, max_value=31, value=15)
    order_weekday = st.number_input("Order Weekday (0=Mon, 6=Sun)", min_value=0, max_value=6, value=2)
    order_hour = st.number_input("Order Hour", min_value=0, max_value=23, value=14)
    pickup_hour = st.number_input("Pickup Hour", min_value=0, max_value=23, value=15)

# Create DataFrame
input_data = pd.DataFrame([{
    "Agent_Age": agent_age,
    "Agent_Rating": agent_rating,
    "Distance_km": distance_km,
    "Order_Year": order_year,
    "Order_Month": order_month,
    "Order_Day": order_day,
    "Order_Weekday": order_weekday,
    "Order_Hour": order_hour,
    "Pickup_Hour": pickup_hour
}])

st.write("### Input Data Preview:")
st.dataframe(input_data)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Delivery Time"):
    try:
        prediction = model.predict(input_data)
        st.success(f"📦 Estimated Delivery Time: **{prediction[0]:.2f} hours**")
    except Exception as e:
        st.error(f"❌ Prediction failed:\n\n{e}")
        print(f"Model: {model_name} | MAE: {mae:.2f}")
        print(f"Model: {model_name} | MAE: {mae:.2f}")