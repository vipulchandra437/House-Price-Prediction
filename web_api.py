from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from analyze_model import analyze_artifact


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "house_price_model.joblib"
ALLOWED_MODEL_DIR = (BASE_DIR / "artifacts").resolve()
ALLOWED_ANALYZE_DIR = BASE_DIR.resolve()
MAX_BATCH_ROWS = 50000

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit

logger = logging.getLogger(__name__)


def _load_payload(model_path: Path) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    payload = joblib.load(model_path)
    if not isinstance(payload, dict):
        raise ValueError("Model artifact must be a dictionary payload.")

    required = {"model", "feature_columns"}
    missing = required - set(payload.keys())
    if missing:
        text = ", ".join(sorted(missing))
        raise ValueError(f"Model artifact missing required keys: {text}")

    return payload


def _resolve_model_path(candidate: str | None) -> Path:
    if candidate:
        raw_path = Path(candidate)
    else:
        env_path = os.environ.get("HOUSE_PRICE_MODEL_PATH")
        raw_path = Path(env_path) if env_path else DEFAULT_MODEL_PATH

    resolved = (raw_path if raw_path.is_absolute() else (BASE_DIR / raw_path)).resolve()
    if resolved.suffix.lower() != ".joblib":
        raise ValueError("Only .joblib model artifacts are allowed for inference APIs.")

    try:
        resolved.relative_to(ALLOWED_MODEL_DIR)
    except ValueError as exc:
        raise ValueError("Model path must be inside the artifacts directory.") from exc

    return resolved


def _resolve_analysis_path(candidate: str | None) -> Path:
    raw = Path(candidate) if candidate else (BASE_DIR / "House Price Prediction.pkl")
    resolved = (raw if raw.is_absolute() else (BASE_DIR / raw)).resolve()

    if resolved.suffix.lower() not in {".joblib", ".pkl"}:
        raise ValueError("Analysis only supports .joblib or .pkl files.")

    try:
        resolved.relative_to(ALLOWED_ANALYZE_DIR)
    except ValueError as exc:
        raise ValueError("Analysis path must be inside the project directory.") from exc

    return resolved


def _align_features(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    X = df.copy()
    missing_cols = []
    for col in feature_columns:
        if col not in X.columns:
            X[col] = np.nan
            missing_cols.append(col)

    extra_cols = [col for col in X.columns if col not in feature_columns]
    X = X[feature_columns]
    return X, missing_cols, extra_cols


@app.get("/")
def index() -> Any:
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/<path:path>")
def serve_static(path: str) -> Any:
    target = WEB_DIR / path
    if target.exists() and target.is_file():
        return send_from_directory(WEB_DIR, path)
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/api/health")
def health() -> Any:
    return jsonify({"status": "ok"})


@app.get("/api/model-info")
def model_info() -> Any:
    model_path = _resolve_model_path(request.args.get("model_path"))
    payload = _load_payload(model_path)

    metrics = payload.get("metrics", {})
    metadata = payload.get("metadata", {})
    schema = payload.get("feature_schema", {})
    feature_columns = payload.get("feature_columns", [])

    return jsonify(
        {
            "model_path": str(model_path),
            "metrics": metrics,
            "metadata": metadata,
            "target_column": payload.get("target_column"),
            "feature_columns": feature_columns,
            "feature_schema": {
                "numeric_features": schema.get("numeric_features", []),
                "categorical_features": schema.get("categorical_features", []),
                "numeric_summary": schema.get("numeric_summary", {}),
                "categorical_summary": schema.get("categorical_summary", {}),
            },
        }
    )


@app.post("/api/predict")
def predict_single() -> Any:
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    model_path = _resolve_model_path(body.get("model_path"))

    payload = _load_payload(model_path)
    model = payload["model"]
    feature_columns = payload["feature_columns"]

    features = body.get("features")
    if not isinstance(features, dict):
        return jsonify({"error": "Request must include a features object."}), 400

    incoming_df = pd.DataFrame([features])
    X, missing_cols, extra_cols = _align_features(incoming_df, feature_columns)
    prediction = float(model.predict(X)[0])

    return jsonify(
        {
            "prediction": prediction,
            "missing_columns_filled": missing_cols,
            "extra_columns_ignored": extra_cols,
        }
    )


@app.post("/api/predict-batch")
def predict_batch() -> Any:
    model_path = _resolve_model_path(request.form.get("model_path"))
    payload = _load_payload(model_path)
    model = payload["model"]
    feature_columns = payload["feature_columns"]

    if "file" not in request.files:
        return jsonify({"error": "Missing CSV file in multipart form-data under key 'file'."}), 400

    file = request.files["file"]
    raw = file.read()
    if not raw:
        return jsonify({"error": "Uploaded file is empty."}), 400

    df = pd.read_csv(io.BytesIO(raw))
    if len(df) > MAX_BATCH_ROWS:
        return jsonify({"error": f"Uploaded CSV exceeds max row limit ({MAX_BATCH_ROWS})."}), 400

    X, missing_cols, extra_cols = _align_features(df, feature_columns)
    preds = model.predict(X)

    out = df.copy()
    out["predicted_price"] = preds

    stats = {
        "min": float(np.min(preds)) if len(preds) else None,
        "max": float(np.max(preds)) if len(preds) else None,
        "mean": float(np.mean(preds)) if len(preds) else None,
    }

    return jsonify(
        {
            "rows_scored": int(len(out)),
            "missing_columns_filled": missing_cols,
            "extra_columns_ignored": extra_cols,
            "prediction_stats": stats,
            "preview": out.head(25).to_dict(orient="records"),
        }
    )


@app.get("/api/analyze-legacy")
def analyze_legacy() -> Any:
    analysis_path = _resolve_analysis_path(request.args.get("path"))
    analysis = analyze_artifact(analysis_path)
    return jsonify(analysis)


@app.errorhandler(ValueError)
def handle_bad_request(exc: ValueError) -> Any:
    return jsonify({"error": str(exc)}), 400


@app.errorhandler(FileNotFoundError)
def handle_not_found(exc: FileNotFoundError) -> Any:
    return jsonify({"error": str(exc)}), 404


@app.errorhandler(Exception)
def handle_error(exc: Exception) -> Any:
    if isinstance(exc, HTTPException):
        return jsonify({"error": exc.description}), int(exc.code or 500)

    logger.exception("Unhandled server error")
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=8000, debug=debug_mode)
