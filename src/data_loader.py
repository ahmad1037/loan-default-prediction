from src.config import DATA_DIR
import pandas as pd

def load_data():
    df = pd.read_csv(DATA_DIR / "raw/loan_default.csv")
    return df
