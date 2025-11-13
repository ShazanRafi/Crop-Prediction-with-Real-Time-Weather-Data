from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import requests
import numpy as np
import pickle
import datetime
import logging

app = FastAPI(
    title="🌾 Crop Prediction API",
    description="Predicts the best crop using real-time weather and dataset-based location data.",
    version="1.3"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


logging.basicConfig(level=logging.INFO)


try:
    with open("DecisionTree.pkl", "rb") as file:
        model, df = pickle.load(file)
    logging.info("✅ Model and dataset loaded successfully: DecisionTree.pkl")
except Exception as e:
    logging.error(f"❌ Error loading model or dataset: {e}")
    model, df = None, None


API_KEY = "94112c7cc0384c50b358418df96dac8c"
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"


def get_weather_data(location: str):
    params = {"q": location, "appid": API_KEY, "units": "metric"}
    response = requests.get(BASE_URL, params=params)
    data = response.json()

    if data.get("cod") != 200:
        logging.warning(f"⚠️ Weather data unavailable for '{location}': {data}")
        return None

    return {
        "Temperature": data["main"]["temp"],
        "Humidity": data["main"]["humidity"],
        "Rainfall": data.get("rain", {}).get("1h", 0),
        "Sun_hours": 8,
    }


def get_location_data(location: str):
    if df is None or "location" not in df.columns:
        return None

    matched = df[df["location"].str.lower() == location.lower()]
    if matched.empty:
        logging.info(f"📍 No matching data for '{location}' found in dataset.")
        return None

    row = matched.iloc[0]
    return {
        "Crop_Year": int(row.get("Crop_Year", datetime.datetime.now().year)),
        "Area": float(row.get("Area", 1000)),
        "Rainfall": float(row.get("Rainfall", 0)),
        "Humidity": float(row.get("Humidity", 50)),
        "Sun_hours": float(row.get("Sun_hours", 8)),
        "Temperature": float(row.get("Temperature", 25))
    }


def get_features(location: str):
    dataset_data = get_location_data(location)
    weather_data = get_weather_data(location)

    if dataset_data is None and weather_data is None:
        return None

    crop_year = dataset_data["Crop_Year"] if dataset_data else datetime.datetime.now().year
    area = dataset_data["Area"] if dataset_data else 1000
    temp = weather_data["Temperature"] if weather_data else dataset_data.get("Temperature", 25)
    rainfall = weather_data["Rainfall"] if weather_data else dataset_data.get("Rainfall", 0)
    humidity = weather_data["Humidity"] if weather_data else dataset_data.get("Humidity", 50)
    sun_hours = weather_data["Sun_hours"] if weather_data else dataset_data.get("Sun_hours", 8)

    features = np.array([[crop_year, area, temp, rainfall, humidity, sun_hours]])
    return features


@app.get("/")
def read_root():
    return {"message": "🌾 Crop Prediction API is running!"}


@app.get("/predict")
def predict_crop(location: str = Query(..., description="City or location name")):
    if model is None:
        return JSONResponse(status_code=500, content={"error": "Model not loaded on server."})

    features = get_features(location)

    if features is None:
        return JSONResponse(status_code=400, content={"error": f"No data available for '{location}'"})

    try:
        prediction = model.predict(features)
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return JSONResponse(status_code=500, content={"error": "Prediction failed."})

    return {"predicted_crop": str(prediction[0])}
