import streamlit as st
import numpy as np

st.title("Heart Disease Prediction")

# User Inputs
age = st.number_input("Enter Age")

bp = st.number_input("Enter Blood Pressure")

chol = st.number_input("Enter Cholesterol")

# Predict Button
if st.button("Predict"):

    # Simple prediction logic
    if age > 50 or bp > 140 or chol > 240:

        st.error("Heart Disease Risk Present")

    else:

        st.success("No Heart Disease Risk")