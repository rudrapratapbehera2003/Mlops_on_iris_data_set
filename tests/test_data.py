import pandas as pd
from src.data.ingest import load_data
from src.data.validate import validate_data

def test_data_loading():
    df = load_data()
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] > 0

def test_data_validation():
    df = load_data()
    validate_data(df)
