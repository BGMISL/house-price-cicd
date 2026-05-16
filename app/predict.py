import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

model = joblib.load("models/house_price_model.pkl")

encoder = LabelEncoder()
encoder.fit(["rural", "suburban", "urban"])

area = 1600
rooms = 3
location = "urban"

location_encoded = encoder.transform([location])[0]

data = pd.DataFrame({
    "area": [area],
    "rooms": [rooms],
    "location": [location_encoded]
})

prediction = model.predict(data)

print("Predicted Price:", prediction[0])