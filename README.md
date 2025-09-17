# Climate & Environmental Monitoring (Air Quality Prediction)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Put a CSV file at `data/example_air_quality.csv` with columns:
```
timestamp, pm25, temp, humidity, wind_speed
```

## Run
- Train: `python train_model.py`
- Predict: `python predict.py`
- Visualize: `python visualize.py`
- API: `uvicorn app:app --reload`
