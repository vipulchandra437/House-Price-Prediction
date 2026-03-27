# House Price Prediction

This project now includes a professional workflow for training, analysis, and deployment-style inference.

Recent upgrades include:

- cross-validated model selection across multiple regressors
- stricter API path validation and safer error handling
- automated pytest coverage for artifact and API behavior

## Files

- `House Price Prediction.pkl`: Existing pickle in this folder. It is an unfitted `LinearRegression` object.
- `train_model.py`: Trains an end-to-end preprocessing + regression pipeline and saves model metadata.
- `predict.py`: Loads trained artifact, aligns input schema, and writes predictions + JSON summary.
- `analyze_model.py`: Produces structured analysis for any `.joblib` or `.pkl` artifact.
- `app.py`: Streamlit UI for model overview, single prediction, batch prediction, and existing PKL analysis.
- `web_api.py`: Flask API and static web server for HTML/CSS/JS interface.
- `web/index.html`: Professional web dashboard UI.
- `web/styles.css`: Industry-style visual system and responsive layout.
- `web/app.js`: Frontend logic for model loading, single prediction, batch scoring, and artifact analysis.
- `requirements.txt`: Python dependencies.

## Setup

1. Create or activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train

Run training with your dataset path and target column name:

```bash
python train_model.py --data data/train.csv --target SalePrice
```

Optional arguments:

- `--model-out artifacts/house_price_model.joblib`
- `--report-out artifacts/training_report.json`
- `--model-version 1.0.0`
- `--test-size 0.2`
- `--random-state 42`
- `--cv-folds 5`

The script performs cross-validation across multiple model candidates, picks the best model by CV RMSE, then prints MAE, RMSE, and R2 on the holdout split.

It saves:

- model artifact (`.joblib`) with preprocessing, model, metrics, schema, metadata
- cross-validation summary for all candidates and selected model metadata
- training report (`.json`) for audit-friendly tracking

## Predict

Run inference on a CSV file:

```bash
python predict.py --input data/new_houses.csv --model artifacts/house_price_model.joblib --output predictions.csv
```

Output CSV includes a new column: `predicted_price`.

Also generates `prediction_summary.json` with:

- rows scored
- missing columns auto-filled
- extra columns ignored
- prediction value statistics

## Analyze Model Artifact

Analyze any serialized model and export a JSON report:

```bash
python analyze_model.py --model artifacts/house_price_model.joblib --output artifacts/model_analysis.json
```

You can also analyze the old PKL:

```bash
python analyze_model.py --model "House Price Prediction.pkl" --output artifacts/legacy_pkl_analysis.json
```

## UI App

Run the professional UI:

```bash
streamlit run app.py
```

UI sections:

- Model Overview: metrics, metadata, and schema inspection
- Single Prediction: form-based scoring
- Batch Prediction: upload CSV and download predictions
- Analyze Existing PKL: inspect and validate legacy artifacts

## HTML and JS Web Interface

Run a production-style browser UI with Flask API:

```bash
python web_api.py
```

Open:

```text
http://127.0.0.1:8000
```

Web capabilities:

- Professional dashboard KPIs (R2, RMSE, MAE, feature count)
- Dynamic single-record prediction form generated from model schema
- Batch CSV scoring with preview table and prediction stats
- Legacy `.pkl` analysis panel

Security hardening:

- inference model loading is restricted to `.joblib` files inside `artifacts/`
- legacy analysis is restricted to project-local `.joblib` and `.pkl` files
- global exception handling avoids leaking internal stack details

You can override model path by editing the field in the UI, or by setting env var:

```bash
HOUSE_PRICE_MODEL_PATH=artifacts/house_price_model.joblib
```

## Note About Existing PKL

The existing `House Price Prediction.pkl` was saved from a different scikit-learn version and is not fitted. Use `train_model.py` to generate a fresh trained artifact for reliable predictions.

## Test

Run automated tests:

```bash
pytest -q
```
