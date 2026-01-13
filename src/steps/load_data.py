import pandas as pd
from zenml import step

@step
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df
