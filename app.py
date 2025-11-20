from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

# Load Model
with open("DecisionTree.pkl", "rb") as file:
    model, df = pickle.load(file)

app = FastAPI(title="Crop Prediction API")

# Request Format
class CropInput(BaseModel):
    Crop_Year: int
    Area: float
    Temparetue: float
    Rainfall: float
    Humidity: float
    Sun_hours: float


@app.get("/")
def home():
    return {"message": "Crop Prediction API is running!"}


@app.post("/predict")
def predict_crop(data: CropInput):
    # Convert input to NumPy array
    input_data = np.array([[ 
        data.Crop_Year,
        data.Area,
        data.Temparetue,
        data.Rainfall,
        data.Humidity,
        data.Sun_hours
    ]])

    # Make prediction
    prediction = model.predict(input_data)[0]

    return {
        "predicted_crop": str(prediction)
    }


