import plotly.express as px
import streamlit as st
from utils import load_data

st.set_page_config(page_title="Analytics Dashboard", page_icon="📈", layout="wide")
st.title("📈 Analytics Dashboard")

df = load_data()

c1, c2, c3 = st.columns(3)
selected_risk = c1.multiselect("Risk Level", sorted(df["risk_level"].unique()), default=sorted(df["risk_level"].unique()))
min_attendance = c2.slider("Minimum Attendance Rate", 40, 100, 40)
min_homework = c3.slider("Minimum Homework Completion", 0, 100, 0)
filtered = df[(df["risk_level"].isin(selected_risk)) & (df["attendance_rate"] >= min_attendance) & (df["homework_completion"] >= min_homework)]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Students", f"{len(filtered):,}")
k2.metric("Average Final Grade", f"{filtered['final_grade'].mean():.1f}")
k3.metric("Average Attendance", f"{filtered['attendance_rate'].mean():.1f}%")
k4.metric("Pass Rate", f"{filtered['passed'].mean():.1%}")

st.subheader("Performance Patterns")
col1, col2 = st.columns(2)
with col1:
    fig = px.scatter(filtered, x="study_hours_per_week", y="final_grade", color="risk_level", size="attendance_rate", hover_data=["homework_completion", "sleep_hours"], title="Study Hours vs Final Grade")
    st.plotly_chart(fig, use_container_width=True)
with col2:
    fig = px.box(filtered, x="risk_level", y="attendance_rate", color="risk_level", title="Attendance by Risk Level")
    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    fig = px.histogram(filtered, x="final_grade", color="risk_level", nbins=25, title="Final Grade Distribution")
    st.plotly_chart(fig, use_container_width=True)
with col4:
    avg = filtered.groupby("tutoring_support", as_index=False)["final_grade"].mean()
    fig = px.bar(avg, x="tutoring_support", y="final_grade", title="Average Grade by Tutoring Support")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Correlation Matrix")
numeric_df = filtered.select_dtypes(include="number")
fig = px.imshow(numeric_df.corr(), text_auto=True, aspect="auto", title="Numeric Feature Correlations")
st.plotly_chart(fig, use_container_width=True)

with st.expander("View Dataset Sample"):
    st.dataframe(filtered.head(50), use_container_width=True)
