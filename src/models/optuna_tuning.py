import pandas as pd
import optuna
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


DATA_PATH = "data/processed/waste_text_v1.csv"

def objective(trial):
    # Hyperparameters to optimize
    C = trial.suggest_float("C", 0.01, 10.0, log=True)
    ngram_range = trial.suggest_categorical(
        "ngram_range", [(1, 1), (1, 2)]
    )

    # Load data
    df = pd.read_csv(DATA_PATH)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Vectorization
    vectorizer = TfidfVectorizer(ngram_range=ngram_range)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Model
    model = LogisticRegression(max_iter=1000, C=C)
    model.fit(X_train_vec, y_train)

    # Evaluation
    preds = model.predict(X_test_vec)
    f1 = f1_score(y_test, preds, average="macro")

    # Log to MLflow
    with mlflow.start_run(nested=True):
        mlflow.log_param("C", C)
        mlflow.log_param("ngram_range", str(ngram_range))
        mlflow.log_metric("f1_macro", f1)

    return f1


if __name__ == "__main__":
    mlflow.set_experiment("Waste_Classification_Optuna")

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=5)

    print("Best trial:")
    print(study.best_trial.params)
    print("Best F1:", study.best_trial.value)
