# Customer Churn Prediction Pipeline

An end-to-end supervised machine-learning project for predicting whether a telecom customer is likely to leave a subscription service. It includes data preparation, feature engineering, model comparison and hyperparameter tuning, evaluation, a REST API, tests, and Docker deployment support.

## Project structure

```text
Customer_churn/
├── data/
│   ├── raw/                  # Place the CSV dataset here
│   └── README.md
├── artifacts/                # Trained model and evaluation metrics (generated)
├── src/churn_prediction/
│   ├── __init__.py
│   ├── features.py
│   ├── train.py
│   └── api.py
├── tests/
│   └── test_features.py
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── render.yaml
└── .gitignore
```

## 1. Dataset

This project is designed for the IBM Telco Customer Churn dataset. Download the CSV and save it as:

`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

See [data/README.md](data/README.md) for dataset details and instructions. The dataset is not bundled in this repository.

## 2. Set up locally

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/deepsinghfr/Customer_churn.git
cd Customer_churn
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## 3. Train and evaluate

```bash
python -m churn_prediction.train --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The training script cleans and engineers features, performs a stratified train/test split, tunes Logistic Regression and Random Forest pipelines with five-fold cross-validation, selects the best model by ROC-AUC, evaluates it on held-out data, and saves the fitted pipeline to `artifacts/churn_model.joblib` and metrics to `artifacts/metrics.json`.

Metrics are generated from the dataset when training runs; no performance numbers are hard-coded in this README.

## 4. Run the REST API

Train the model first, then run:

```bash
uvicorn churn_prediction.api:app --host 0.0.0.0 --port 8000
```

Open interactive API documentation at http://127.0.0.1:8000/docs.

### Example request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \\
  -H "Content-Type: application/json" \\
  -d '{
    "customer": {
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "Yes",
      "Dependents": "No",
      "tenure": 12,
      "PhoneService": "Yes",
      "MultipleLines": "No",
      "InternetService": "DSL",
      "OnlineSecurity": "No",
      "OnlineBackup": "Yes",
      "DeviceProtection": "No",
      "TechSupport": "No",
      "StreamingTV": "No",
      "StreamingMovies": "No",
      "Contract": "Month-to-month",
      "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check",
      "MonthlyCharges": 70.0,
      "TotalCharges": 840.0
    }
  }'
```

The response includes a predicted churn label and estimated churn probability. Input fields follow the IBM Telco dataset schema; optional fields such as `customerID` and `Churn` are ignored.

Endpoints:
- `GET /` — service information
- `GET /health` — model availability
- `POST /predict` — one customer
- `POST /predict/batch` — multiple customers

## 5. Run tests

```bash
pytest
```

## 6. Docker

After training the model locally:

```bash
docker build -t customer-churn-api .
docker run --rm -p 8000:8000 customer-churn-api
```

The image expects `artifacts/churn_model.joblib` to exist before building.

## 7. Deployment

A starter Render Blueprint is provided in `render.yaml`. Create a Render Web Service from this repository and ensure the trained model artifact is available in the build context. For reproducible deployment, train before deployment or adapt the build process to retrieve a versioned artifact from secure object storage.

## Notes

- This is an educational demonstration, not a production-ready decision system.
- Churn probabilities are model estimates, not certainty.
- Evaluate fairness, calibration, drift, privacy, and business impact before operational use.
- Never commit customer-identifiable data or credentials.
