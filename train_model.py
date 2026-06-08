import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DATA_PATH = os.path.join(DATA_DIR, "student_success_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "student_success_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.pkl")


def generate_student_data(n=800):
    rng = np.random.default_rng(RANDOM_STATE)
    study_hours = np.clip(rng.normal(12, 5, n), 0, 30).round(1)
    attendance_rate = np.clip(rng.normal(82, 12, n), 40, 100).round(1)
    previous_grade = np.clip(rng.normal(76, 13, n), 35, 100).round(1)
    homework_completion = np.clip(rng.normal(78, 18, n), 0, 100).round(1)
    sleep_hours = np.clip(rng.normal(7, 1.4, n), 3, 10).round(1)
    internet_access = rng.choice(["Yes", "No"], n, p=[0.88, 0.12])
    tutoring_support = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
    extracurricular = rng.choice(["Low", "Moderate", "High"], n, p=[0.25, 0.55, 0.20])
    parent_education = rng.choice(["High School", "Associate", "Bachelor", "Graduate"], n, p=[0.32, 0.22, 0.31, 0.15])

    score = (
        0.32 * previous_grade +
        0.25 * attendance_rate +
        0.18 * homework_completion +
        0.85 * study_hours +
        1.6 * sleep_hours +
        np.where(internet_access == "Yes", 4, -5) +
        np.where(tutoring_support == "Yes", 3.5, 0) +
        np.select([extracurricular == "Low", extracurricular == "Moderate", extracurricular == "High"], [0, 2, -1]) +
        np.select([parent_education == "High School", parent_education == "Associate", parent_education == "Bachelor", parent_education == "Graduate"], [0, 1.5, 3, 4]) +
        rng.normal(0, 9, n)
    )
    final_grade = np.clip(score, 0, 100).round(1)
    risk_level = pd.cut(final_grade, bins=[-1, 59, 74, 100], labels=["High Risk", "Moderate Risk", "Low Risk"])
    passed = (final_grade >= 60).astype(int)

    return pd.DataFrame({
        "study_hours_per_week": study_hours,
        "attendance_rate": attendance_rate,
        "previous_grade": previous_grade,
        "homework_completion": homework_completion,
        "sleep_hours": sleep_hours,
        "internet_access": internet_access,
        "tutoring_support": tutoring_support,
        "extracurricular_activity": extracurricular,
        "parent_education": parent_education,
        "final_grade": final_grade,
        "risk_level": risk_level.astype(str),
        "passed": passed
    })


def train():
    df = generate_student_data()
    df.to_csv(DATA_PATH, index=False)

    target = "passed"
    drop_cols = ["passed", "final_grade", "risk_level"]
    X = df.drop(columns=drop_cols)
    y = df[target]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE)
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    best_name = None
    best_pipeline = None
    best_score = -1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        cv_scores[name] = scores.mean()
        if scores.mean() > best_score:
            best_name = name
            best_pipeline = pipe
            best_score = scores.mean()

    param_grid = {
        "model__n_estimators": [80],
        "model__max_depth": [5, None],
        "model__min_samples_split": [2, 5]
    }
    rf_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", RandomForestClassifier(random_state=RANDOM_STATE))])
    grid = GridSearchCV(rf_pipe, param_grid=param_grid, cv=cv, scoring="f1", n_jobs=1)
    grid.fit(X_train, y_train)

    if grid.best_score_ >= best_score:
        best_name = "Tuned Random Forest"
        best_pipeline = grid.best_estimator_
        best_score = grid.best_score_
    else:
        best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "best_model": best_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "cv_scores": cv_scores,
        "feature_columns": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }

    try:
        transformed_features = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        importances = best_pipeline.named_steps["model"].feature_importances_
        metrics["feature_importance"] = pd.DataFrame({
            "feature": transformed_features,
            "importance": importances
        }).sort_values("importance", ascending=False)
    except Exception:
        metrics["feature_importance"] = pd.DataFrame(columns=["feature", "importance"])

    joblib.dump(best_pipeline, MODEL_PATH)
    joblib.dump(metrics, METRICS_PATH)
    print(f"Saved dataset to {DATA_PATH}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Best model: {best_name}")
    print({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})


if __name__ == "__main__":
    train()
