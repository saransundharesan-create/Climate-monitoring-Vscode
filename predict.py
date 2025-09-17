import joblib
import pandas as pd
from data_loader import load_csv, engineer_features

def predict_latest(model_path="models/rf_pm25.joblib", data_path="data/example_air_quality.csv"):
    df = load_csv(data_path)
    df = engineer_features(df)
    model = joblib.load(model_path)
    X_recent = df.drop(columns=["timestamp","pm25"]).tail(24)
    preds = model.predict(X_recent)
    out = pd.DataFrame({
        "timestamp": df["timestamp"].tail(len(preds)).values,
        "observed_pm25": df["pm25"].tail(len(preds)).values,
        "predicted_pm25": preds
    })
    return out

if __name__ == "__main__":
    df_out = predict_latest()
    print(df_out.tail())
