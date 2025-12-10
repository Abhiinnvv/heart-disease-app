import streamlit as st
import numpy as np
import joblib

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")


st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")
st.title("❤️ Heart Disease Prediction App")
st.write("Enter your health metrics below to predict the risk of heart disease.")

# User input in a single column or two columns
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    bp = st.number_input("Blood Pressure (mmHg)", 50, 200, 120)
    chol = st.number_input("Cholesterol Level (mg/dL)", 100, 400, 200)
    exercise = st.selectbox("Exercise Habits", ["Yes", "No"])

with col2:
    smoking = st.selectbox("Smoking", ["Yes", "No"])
    family_hd = st.selectbox("Family Heart Disease", ["Yes", "No"])
    diabetes = st.selectbox("Diabetes", ["Yes", "No"])
    bmi = st.number_input("BMI", 10.0, 50.0, 22.0)


# Map categorical inputs to 0/1
gender = 1 if gender == "Male" else 0
exercise = 1 if exercise == "Yes" else 0
smoking = 1 if smoking == "Yes" else 0
family_hd = 1 if family_hd == "Yes" else 0
diabetes = 1 if diabetes == "Yes" else 0

# Prediction button
if st.button("Predict"):
    input_data = np.array([[age, gender, bp, chol, exercise, smoking, family_hd, diabetes, bmi]])
    
    # Scale input and predict
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    # Display result (keep your old UI display)
    st.markdown("---")
    st.subheader("💓 Prediction Result")

    col1, col2 = st.columns(2)

    if prediction == 1:
        with col1:
            st.metric(label="Risk Level", value="High", delta="⚠️ Take precautions")
        with col2:
            st.warning("The model predicts a **high risk of heart disease** based on your inputs.")
    else:
        with col1:
            st.metric(label="Risk Level", value="Low", delta="✅ Keep it up!")
        with col2:
            st.success("The model predicts a **low risk of heart disease** based on your inputs.")

    st.markdown("### Tips:")
    if prediction == 1:
        st.info("""
- Consult a doctor for further evaluation.
- Maintain a healthy diet and regular exercise.
- Avoid smoking and excess alcohol.
- Monitor blood pressure and cholesterol levels.
""")
    else:
        st.info("""
- Continue healthy lifestyle habits.
- Regular exercise and balanced diet are key.
- Monitor health periodically.
""")
    st.markdown("---")

