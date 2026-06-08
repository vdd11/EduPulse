import pandas as pd
import streamlit as st
from utils import load_model, risk_label

st.set_page_config(page_title="Student Predictor", page_icon="🎯", layout="wide")
st.title("🎯 Student Success Predictor")
st.write("Enter student information to estimate pass probability and academic risk level.")

model = load_model()

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        study_hours = st.slider("Study Hours per Week", 0.0, 30.0, 12.0, 0.5)
        attendance = st.slider("Attendance Rate (%)", 40.0, 100.0, 82.0, 0.5)
        previous_grade = st.slider("Previous Grade", 35.0, 100.0, 76.0, 0.5)
    with col2:
        homework = st.slider("Homework Completion (%)", 0.0, 100.0, 78.0, 0.5)
        sleep = st.slider("Sleep Hours per Night", 3.0, 10.0, 7.0, 0.5)
        internet = st.selectbox("Internet Access", ["Yes", "No"])
    with col3:
        tutoring = st.selectbox("Tutoring Support", ["No", "Yes"])
        extracurricular = st.selectbox("Extracurricular Activity", ["Low", "Moderate", "High"], index=1)
        parent_education = st.selectbox("Parent Education", ["High School", "Associate", "Bachelor", "Graduate"], index=2)

    submitted = st.form_submit_button("Predict Student Outcome")

if submitted:
    input_df = pd.DataFrame([{ 
        "study_hours_per_week": study_hours,
        "attendance_rate": attendance,
        "previous_grade": previous_grade,
        "homework_completion": homework,
        "sleep_hours": sleep,
        "internet_access": internet,
        "tutoring_support": tutoring,
        "extracurricular_activity": extracurricular,
        "parent_education": parent_education,
    }])

    probability = model.predict_proba(input_df)[0, 1]
    prediction = model.predict(input_df)[0]
    label, recommendation = risk_label(probability)

    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", "Pass" if prediction == 1 else "Fail")
    c2.metric("Pass Probability", f"{probability:.1%}")
    c3.metric("Risk Level", label)

    st.subheader("Recommended Intervention Plan")
    st.write(recommendation)

    suggestions = []
    if attendance < 75:
        suggestions.append("Increase attendance consistency with weekly check-ins.")
    if homework < 70:
        suggestions.append("Create a homework completion plan with smaller weekly milestones.")
    if study_hours < 8:
        suggestions.append("Increase study time using 30–45 minute focused review blocks.")
    if previous_grade < 70:
        suggestions.append("Review prerequisite concepts before moving to new material.")
    if tutoring == "No" and probability < 0.75:
        suggestions.append("Add tutoring support for targeted skill gaps.")

    if suggestions:
        for item in suggestions:
            st.write(f"- {item}")
    else:
        st.success("Student profile looks strong. Continue monitoring progress and maintaining current habits.")

    with st.expander("Input Sent to Model"):
        st.dataframe(input_df, use_container_width=True)
