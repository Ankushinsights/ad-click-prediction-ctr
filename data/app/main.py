from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/model.pkl")

@app.get("/")
def home():
    return {"message": "CTR API Running"}

@app.post("/predict")
def predict(hour: int, device: int, banner: int):
    data = np.array([[hour, device, banner]])
    pred = model.predict(data)[0]
    return {"click_prediction": int(pred)}
