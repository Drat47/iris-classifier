# Iris Classifier (AI/ML + FastAPI)
Trains a RandomForest model on the Iris dataset and exposes a /predict API.

## How to Run
```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload