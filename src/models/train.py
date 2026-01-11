import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import joblib
import os

# ======================
# Configuration
# ======================
DATA_PATH = "data/processed/waste_text_v1.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# ======================
# MLflow experiment
# ======================
mlflow.set_experiment("Waste_Classification")

with mlflow.start_run():

    # ======================
    # Load data
    # ======================
    df = pd.read_csv(DATA_PATH)

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ======================
    # Vectorization
    # ======================
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # ======================
    # Model
    # ======================
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs"
    )

    model.fit(X_train_vec, y_train)

    # ======================
    # Evaluation
    # ======================
    preds = model.predict(X_test_vec)
    f1 = f1_score(y_test, preds, average="macro")

    # ======================
    # MLflow logging
    # ======================
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("ngram_range", "(1,2)")
    mlflow.log_param("max_features", 5000)
    mlflow.log_param("C", 1.0)

    mlflow.log_metric("f1_macro", f1)

    # ======================
    # Save artifacts
    # ======================
    joblib.dump(model, f"{MODEL_DIR}/model.joblib")
    joblib.dump(vectorizer, f"{MODEL_DIR}/vectorizer.joblib")

    mlflow.log_artifact(f"{MODEL_DIR}/model.joblib")
    mlflow.log_artifact(f"{MODEL_DIR}/vectorizer.joblib")

    # ======================
    # Log model with MLflow
    # ======================
    mlflow.sklearn.log_model(
        model,
        artifact_path="model"
    )

    print(f"Training finished — F1-macro: {f1}")
