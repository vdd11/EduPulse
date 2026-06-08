from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_success_data.csv"
MODEL_PATH = BASE_DIR / "models" / "student_success_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.pkl"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_metrics():
    return joblib.load(METRICS_PATH)

def risk_label(probability):
    if probability >= 0.80:
        return "Low Risk", "Student is likely to pass. Maintain current habits and monitor consistency."
    if probability >= 0.60:
        return "Moderate Risk", "Student is near the threshold. Add structured review and attendance support."
    return "High Risk", "Student needs targeted intervention, tutoring, and progress monitoring."
