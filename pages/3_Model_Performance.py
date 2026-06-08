import pandas as pd
import plotly.express as px
import streamlit as st
from utils import load_metrics

st.set_page_config(page_title="Model Performance", page_icon="🧠", layout="wide")
st.title("🧠 Model Performance")
metrics = load_metrics()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Best Model", metrics["best_model"])
m2.metric("Accuracy", f"{metrics['accuracy']:.1%}")
m3.metric("Precision", f"{metrics['precision']:.1%}")
m4.metric("Recall", f"{metrics['recall']:.1%}")
m5.metric("F1 Score", f"{metrics['f1']:.1%}")

st.subheader("Model Comparison")
cv_df = pd.DataFrame({"Model": list(metrics["cv_scores"].keys()), "Cross-Validated F1": list(metrics["cv_scores"].values())})
fig = px.bar(cv_df, x="Model", y="Cross-Validated F1", title="Cross-Validated Model Scores")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Confusion Matrix")
cm = metrics["confusion_matrix"]
cm_df = pd.DataFrame(cm, index=["Actual Fail", "Actual Pass"], columns=["Predicted Fail", "Predicted Pass"])
fig = px.imshow(cm_df, text_auto=True, aspect="auto", title="Confusion Matrix")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Feature Importance")
fi = metrics["feature_importance"].head(15).copy()
fi["feature"] = fi["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
fig = px.bar(fi.sort_values("importance"), x="importance", y="feature", orientation="h", title="Top Predictive Features")
st.plotly_chart(fig, use_container_width=True)

with st.expander("Classification Report"):
    st.json(metrics["classification_report"])
