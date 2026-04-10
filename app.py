import streamlit as st
import numpy as np
import pickle

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="wide"
)

# -------------------------------
# Load Model (Cache)
# -------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# -------------------------------
# Header
# -------------------------------
st.title("🩺 Diabetes Prediction App")
st.markdown("### Predict your diabetes risk instantly using Machine Learning")

st.markdown("---")

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("📊 Enter Patient Details")

pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, 1)
glucose = st.sidebar.number_input("Glucose Level", 0, 200, 120)
blood_pressure = st.sidebar.number_input("Blood Pressure", 0, 150, 70)
skin_thickness = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.number_input("Insulin", 0, 900, 80)
bmi = st.sidebar.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.sidebar.number_input("Age", 1, 120, 30)

# -------------------------------
# Layout Columns
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Input Summary")
    st.write(f"Pregnancies: {pregnancies}")
    st.write(f"Glucose: {glucose}")
    st.write(f"BMI: {bmi}")
    st.write(f"Age: {age}")

with col2:
    st.subheader("📊 Prediction")

    if st.button("Predict 🚀"):
        try:
            input_data = np.array([[pregnancies, glucose, blood_pressure,
                                    skin_thickness, insulin, bmi, dpf, age]])

            prediction = model.predict(input_data)

            if prediction[0] == 1:
                st.error("⚠️ High Risk of Diabetes")
            else:
                st.success("✅ Low Risk of Diabetes")

            # Probability
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(input_data)
                st.info(f"Confidence: {np.max(prob)*100:.2f}%")

        except Exception as e:
            st.error(f"Error: {e}")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("✨ Made by Vedant Nachankar")
