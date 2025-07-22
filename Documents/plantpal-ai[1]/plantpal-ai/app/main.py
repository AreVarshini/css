from fastapi import FastAPI
from app.schemas import RoomData
import joblib
import numpy as np

app = FastAPI()
model = joblib.load("model/plant_model.pkl")

@app.post("/plant-predict")
def predict(data: RoomData):
    x = np.array([[data.temperature, data.humidity, data.appliance_usage]])
    pred = model.predict(x)[0]
    prob = model.predict_proba(x)[0][1] * 100

    if pred == 1:
        return {
            "score": round(prob, 2),
            "plant_suggestion": "Snake Plant",
            "emoji": "🌿",
            "care_tip": "This room is great for plants! Just water weekly."
        }
    else:
        return {
            "score": round(prob, 2),
            "plant_suggestion": "Cactus",
            "emoji": "🌵",
            "care_tip": "Dry and rough? Get a cactus. Low maintenance."
        }
