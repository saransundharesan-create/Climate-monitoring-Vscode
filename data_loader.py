import pandas as pd
from sklearn.model_selection import train_test_split

def load_csv(path="data/example_air_quality.csv", parse_dates=["timestamp"]):
    df = pd.read_csv(path, parse_dates=parse_dates)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def engineer_features(df):
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    for lag in (1,2,3):
        df[f"pm25_lag_{lag}"] = df["pm25"].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df

def get_train_test(df, target="pm25", test_size=0.2, random_state=42):
    X = df.drop(columns=["timestamp", target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
