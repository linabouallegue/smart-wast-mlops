from fastapi import FastAPI
import joblib

app = FastAPI()

@app.post("/predict")
def predict(text: str):
    return {"prediction": "plastique"}
