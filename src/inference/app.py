from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Création de l'application
app = FastAPI(title="Smart Waste API")

# Charger les données pour entraîner un modèle simple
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
