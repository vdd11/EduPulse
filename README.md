# EduPulse AI: Student Success Analytics Dashboard

EduPulse AI is a machine learning web application built with Streamlit that predicts student pass/fail outcomes and provides an interactive analytics dashboard for academic performance patterns.

## Features

- Student pass/fail prediction using a trained Scikit-Learn model
- Real-time pass probability and academic risk label
- Personalized intervention recommendations
- Interactive analytics dashboard with Plotly visualizations
- Model performance page with accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and feature importance
- Ready for deployment on Render

## Tech Stack

Python, Pandas, NumPy, Scikit-Learn, Streamlit, Plotly, Joblib, Render

## Project Structure

```text
edupulse_ai/
├── app.py
├── train_model.py
├── utils.py
├── requirements.txt
├── render.yaml
├── Procfile
├── data/
│   └── student_success_data.csv
├── models/
│   ├── student_success_model.pkl
│   └── model_metrics.pkl
└── pages/
    ├── 1_Analytics_Dashboard.py
    ├── 2_Student_Predictor.py
    └── 3_Model_Performance.py
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the Model

```bash
python train_model.py
```

## Deploy on Render

1. Push this project to GitHub.
2. Go to Render and create a new Web Service.
3. Connect your GitHub repository.
4. Use these settings:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. After deployment, paste your Render link here:

**Live Demo:** Add your Render URL here

## Resume Bullet

Developed and deployed an interactive Student Success Analytics Dashboard using Streamlit, Scikit-Learn, and Plotly, enabling predictive modeling, exploratory data analysis, model evaluation, and real-time academic performance forecasting.
