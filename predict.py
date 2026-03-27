import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run house price predictions.")
    parser.add_argument(
        "--model",
        default="artifacts/house_price_model.joblib",
        help="Path to trained model artifact",
    )
    parser.add_argument("--input", required=True, help="Path to CSV input data")
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Path to save predictions CSV",
    )
    parser.add_argument(
        "--summary-out",
        default="prediction_summary.json",
        help="Path to save prediction summary JSON",
    )
    return parser.parse_args()


def validate_payload(payload: dict[str, Any]) -> None:
    required_keys = {"model", "feature_columns"}
    missing = required_keys - set(payload.keys())
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Model artifact is missing required keys: {missing_text}")

    if not isinstance(payload["feature_columns"], list) or not payload["feature_columns"]:
        raise ValueError("Model artifact feature_columns must be a non-empty list.")


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    payload = joblib.load(model_path)
    if not isinstance(payload, dict):
        raise ValueError("Model artifact must be a dictionary payload.")
    validate_payload(payload)

    model = payload["model"]
    feature_columns = payload["feature_columns"]
    target_column = payload.get("target_column")

    df = pd.read_csv(input_path)
    original_cols = df.columns.tolist()

    if target_column in df.columns:
        df = df.drop(columns=[target_column])

    # Align inference input with the feature schema captured during training.
    X = df.copy()
    missing_cols = []
    for col in feature_columns:
        if col not in X.columns:
            X[col] = np.nan
            missing_cols.append(col)
    X = X[feature_columns]

    extra_cols = [c for c in original_cols if c not in feature_columns and c != target_column]

    predictions = model.predict(X)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = df.copy()
    result["predicted_price"] = predictions
    result.to_csv(output_path, index=False)

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(model_path),
        "input_path": str(input_path),
        "output_path": str(output_path),
        "rows_scored": int(len(result)),
        "missing_columns_filled": missing_cols,
        "extra_columns_ignored": extra_cols,
        "prediction_stats": {
            "min": float(np.min(predictions)) if len(predictions) else None,
            "max": float(np.max(predictions)) if len(predictions) else None,
            "mean": float(np.mean(predictions)) if len(predictions) else None,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Predictions saved to: {output_path}")
    print(f"Summary saved to: {summary_path}")
    if missing_cols:
        print(f"Missing columns auto-filled with NaN: {missing_cols}")
    if extra_cols:
        print(f"Input columns ignored by model schema: {extra_cols}")
    print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
