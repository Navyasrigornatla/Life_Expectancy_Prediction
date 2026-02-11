from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import joblib

# -----------------------------
# Load your trained pipeline
# -----------------------------
model = joblib.load("stacking_model_pipeline.pkl")

# -----------------------------
# Feature mapping
# (API-safe names → Model column names)
# -----------------------------
feature_map = {
    "Year": "Year",
    "Status": "Status",
    "Adult_Mortality": "Adult Mortality",
    "infant_deaths": "infant deaths",
    "Alcohol": "Alcohol",
    "percentage_expenditure": "percentage expenditure",
    "Hepatitis_B": "Hepatitis B",
    "Measles": "Measles",
    "BMI": "BMI",
    "under_five_deaths": "under-five deaths",
    "Polio": "Polio",
    "Total_expenditure": "Total expenditure",
    "Diphtheria": "Diphtheria",
    "HIV_AIDS": "HIV/AIDS",
    "GDP": "GDP",
    "Population": "Population",
    "thinness_1_19_years": "thinness 1-19 years",
    "thinness_5_9_years": "thinness 5-9 years",
    "Income_composition_of_resources": "Income composition of resources",
    "Schooling": "Schooling"
}

# -----------------------------
# Input schema
# -----------------------------
class InputData(BaseModel):
    Year: float
    Status: float   # 0 = Developing, 1 = Developed
    Adult_Mortality: float
    infant_deaths: float
    Alcohol: float
    percentage_expenditure: float
    Hepatitis_B: float
    Measles: float
    BMI: float
    under_five_deaths: float
    Polio: float
    Total_expenditure: float
    Diphtheria: float
    HIV_AIDS: float
    GDP: float
    Population: float
    thinness_1_19_years: float
    thinness_5_9_years: float
    Income_composition_of_resources: float
    Schooling: float

# -----------------------------
# Initialize app
# -----------------------------
app = FastAPI(
    title="Life Expectancy Prediction API",
    description="Predict life expectancy using stacking ensemble model",
    version="1.0"
)

# -----------------------------
# Health check
# -----------------------------
@app.get("/")
def root():
    return {"message": "API is running. Use /predict to get predictions."}

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: List[InputData]):

    rows = []
    for item in data:
        row = {}
        for api_key, model_key in feature_map.items():
            row[model_key] = getattr(item, api_key)
        rows.append(row)

    df = pd.DataFrame(rows)

    predictions = model.predict(df)

    return {"predictions": predictions.tolist()}


# -----------------------------
# Local run
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)