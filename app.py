import streamlit as st
import pandas as pd
import pickle

# Load model and scaler
with open("hose.pkl", "rb") as f:
    model = pickle.load(f)

with open("scale.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("🏠 House Price Prediction")

# Replace these inputs with your actual dataset features
area = st.number_input("Area (sq ft)", min_value=0)
bedrooms = st.number_input("Bedrooms", min_value=1)
bathrooms = st.number_input("Bathrooms", min_value=1)
stories = st.number_input("Stories", min_value=1)

if st.button("Predict Price"):

    input_df = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "stories": [stories]
    })

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"Predicted House Price: ₹{prediction[0]:,.2f}")