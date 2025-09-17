import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from data_loader import load_csv, engineer_features, get_train_test

def main():
    df = load_csv()
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = get_train_test(df)
    model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    print(f"Test RMSE: {rmse:.3f}")
    joblib.dump(model, "models/rf_pm25.joblib")
    print("Saved model to models/rf_pm25.joblib")

if __name__ == "__main__":
    main()
