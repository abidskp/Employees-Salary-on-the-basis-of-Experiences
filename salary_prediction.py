import pandas as pd
import numpy as np
import joblib
import streamlit as st 
model = joblib.load("salary_prediction.joblib")

st.title("To Predict Salary of the Employees")
st.write("This ML models predicts salary of employees on the basis of their experience and designation:")
# input data
Total_Experience = st.number_input("Total years of Experience:", min_value=1,max_value=30)
Team_Lead_Experience = st.number_input("How many years work as Team Lead:", min_value=0)
Project_Manager_Experience = st.number_input("How many years work as Project Manager:", min_value=0)
Certifications = st.number_input("No. of Certifications Got:", min_value=0)
if st.button("Predict the Salary"):
    prediction = model.predict([[
        Total_Experience,
        Team_Lead_Experience,
        Project_Manager_Experience,
        Certifications
        ]])
    st.success(f"Predicted Salary of Employee with these parameters: ${prediction[0]:,.2f}")
