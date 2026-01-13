from src.pipelines.training_pipeline import training_pipeline

if __name__ == "__main__":
    training_pipeline(data_path="data/processed/waste_text_v1.csv")()
