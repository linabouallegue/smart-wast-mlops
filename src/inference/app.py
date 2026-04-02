from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import joblib
import os

# Création de l'application
app = FastAPI(title="Smart Waste API")

# Dossier des modèles
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
VEC_PATH = os.path.join(MODEL_DIR, "vectorizer.joblib")

# Charger les artefacts (Modèle & Vectoriseur)
if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    print("Modèles chargés avec succès depuis les artefacts.")
else:
    # Fallback pour le premier lancement si pas de modèle entraîné
    print("Attention: Artefacts non trouvés. Utilisation du fallback (entraînement temporaire).")
    df = pd.read_csv("data/processed/waste_text_v1.csv")
    X = df["text"]
    y = df["label"]
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_vec, y)

# Schéma de la requête
class WasteRequest(BaseModel):
    text: str

# Route de test
@app.get("/")
def home():
    return {"message": "API Smart Waste fonctionne"}

# Route de prédiction
@app.post("/predict")
def predict(request: WasteRequest):
    text_vec = vectorizer.transform([request.text])
    prediction = model.predict(text_vec)[0]

    return {"poubelle": prediction}
