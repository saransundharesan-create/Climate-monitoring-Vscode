from fastapi import FastAPI
import joblib
import pandas as pd
from data_loader import load_csv, engineer_features

app = FastAPI(title="Air Quality Forecast API")
model = joblib.load("models/rf_pm25.joblib")

@app.get("/predict/latest")
def predict_latest(n: int = 24):
    df = load_csv()
    df = engineer_features(df)
    X = df.drop(columns=["timestamp","pm25"]).tail(n)
    preds = model.predict(X)
    out = pd.DataFrame({
        "timestamp": df["timestamp"].tail(n).astype(str).values,
        "observed_pm25": df["pm25"].tail(n).values,
        "predicted_pm25": preds
    })
    return out.to_dict(orient="records")
