import pandas as pd
import optuna
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import os

DATA_PATH = "data/processed/waste_text_v1.csv"

def objective(trial):
    # Hyperparameters to optimize
    C = trial.suggest_float("C", 0.01, 10.0, log=True)
    max_features = trial.suggest_int("max_features", 1000, 10000)
    
    # Load data
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )
    
    # Vectorization
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Model
    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train_vec, y_train)
    
    # Evaluation
    preds = model.predict(X_test_vec)
    f1 = f1_score(y_test, preds, average="macro")
    
    return f1

if __name__ == "__main__":
    mlflow.set_experiment("Waste_Optimization")
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10)
    
    print(f"Best trial: {study.best_trial.params}")
    
    with mlflow.start_run(run_name="Optuna_Best_Model"):
        mlflow.log_params(study.best_trial.params)
        mlflow.log_metric("best_f1_macro", study.best_value)
