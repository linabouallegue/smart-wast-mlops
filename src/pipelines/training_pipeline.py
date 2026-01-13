from zenml import pipeline
from src.steps.load_data import load_data
from src.steps.train_model import train_model

@pipeline
def training_pipeline(data_path: str):
    df = load_data(data_path)
    train_model(df)
