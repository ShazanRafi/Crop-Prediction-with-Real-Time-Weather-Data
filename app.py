from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pickle

# Load Model
with open("DecisionTree.pkl", "rb") as file:
    model, df = pickle.load(file)

app = FastAPI(title="Crop Prediction API")


# --- Request Format ---
class CropInput(BaseModel):
    Crop_Year: int
    Area: float
    Temparetue: float
    Rainfall: float
    Humidity: float
    Sun_hours: float


# --- Serve index.html ---
@app.get("/", response_class=HTMLResponse)
def serve_home():
    return FileResponse("index.html")


# --- API running status ---
@app.get("/status")
def status():
    return {"message": "Crop Prediction API is running!"}


# --- Crop Prediction API ---
@app.post("/predict")
def predict_crop(data: CropInput):
    input_data = np.array([[ 
        data.Crop_Year,
        data.Area,
        data.Temparetue,
        data.Rainfall,
        data.Humidity,
        data.Sun_hours
    ]])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_crop": str(prediction)
    }


