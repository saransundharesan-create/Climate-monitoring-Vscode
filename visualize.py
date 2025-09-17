import matplotlib.pyplot as plt
from predict import predict_latest

def plot():
    df = predict_latest()
    plt.figure(figsize=(10,5))
    plt.plot(df["timestamp"], df["observed_pm25"], label="observed")
    plt.plot(df["timestamp"], df["predicted_pm25"], label="predicted", linestyle="--")
    plt.xlabel("time")
    plt.ylabel("PM2.5")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot()
