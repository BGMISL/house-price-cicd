import pandas as pd

from app.preprocess import preprocess_data
from app.model import train_model

def test_model():
    data = {
        "area": [1000, 1200],
        "rooms": [2, 3],
        "location": ["urban", "rural"],
        "price": [5000000, 3000000]
    }

    df = pd.DataFrame(data)

    X, y = preprocess_data(df)

    model = train_model(X, y)

    assert model is not None