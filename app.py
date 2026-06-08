import streamlit as st
from utils import load_data, load_metrics

st.set_page_config(
    page_title="EduPulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1e293b 100%); color: #f8fafc; }
[data-testid="stSidebar"] { background-color: #020617; }
.block-container { padding-top: 2rem; }
.metric-card { background: rgba(255,255,255,0.07); padding: 1.2rem; border-radius: 18px; border: 1px solid rgba(255,255,255,0.12); }
.hero { background: rgba(255,255,255,0.08); padding: 2rem; border-radius: 24px; border: 1px solid rgba(255,255,255,0.14); }
.small-muted { color: #cbd5e1; font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

df = load_data()
metrics = load_metrics()

st.markdown("""
<div class='hero'>
<h1>EduPulse AI: Student Success Analytics Dashboard</h1>
<p class='small-muted'>A portfolio-ready machine learning web app that predicts student pass/fail outcomes, analyzes academic performance patterns, and recommends intervention strategies.</p>
</div>
""", unsafe_allow_html=True)

st.write("")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Students Analyzed", f"{len(df):,}")
col2.metric("Model", metrics["best_model"])
col3.metric("Accuracy", f"{metrics['accuracy']:.1%}")
col4.metric("ROC-AUC", f"{metrics['roc_auc']:.1%}")

st.subheader("Project Overview")
st.write("""
This project uses a supervised machine learning pipeline to estimate whether a student is likely to pass based on academic behavior, prior performance, attendance, homework completion, sleep, tutoring support, and other contextual features.
""")

left, right = st.columns([1.1, 1])
with left:
    st.markdown("### Portfolio Features")
    st.write("""
    - End-to-end ML pipeline with preprocessing, model comparison, cross-validation, and hyperparameter tuning
    - Interactive Streamlit dashboard with KPI cards, exploratory charts, and prediction workflow
    - Real-time prediction with pass probability and risk-level interpretation
    - Model evaluation page with metrics, confusion matrix, and feature importance
    - Render deployment configuration included
    """)
with right:
    st.markdown("### Tech Stack")
    st.code("Python · Pandas · NumPy · Scikit-Learn · Streamlit · Plotly · Joblib · Render · GitHub")

st.info("Use the sidebar to open the Analytics Dashboard, Student Predictor, and Model Performance pages.")
