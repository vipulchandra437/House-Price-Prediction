import argparse
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import sklearn


def build_model_pipeline(df: pd.DataFrame, regressor: Any) -> Pipeline:
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )
    return model


def get_candidate_regressors(random_state: int) -> dict[str, Any]:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(random_state=random_state),
    }


def evaluate_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    cv_folds: int,
) -> tuple[str, Pipeline, dict[str, Any]]:
    candidates = get_candidate_regressors(random_state)
    score_card: dict[str, Any] = {}

    for name, regressor in candidates.items():
        pipeline = build_model_pipeline(X_train, regressor)
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_folds,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )

        score_card[name] = {
            "cv_mae_mean": float(-np.mean(cv_results["test_mae"])),
            "cv_rmse_mean": float(-np.mean(cv_results["test_rmse"])),
            "cv_r2_mean": float(np.mean(cv_results["test_r2"])),
            "cv_mae_std": float(np.std(-cv_results["test_mae"])),
            "cv_rmse_std": float(np.std(-cv_results["test_rmse"])),
            "cv_r2_std": float(np.std(cv_results["test_r2"])),
        }

    selected_name = min(score_card, key=lambda model_name: score_card[model_name]["cv_rmse_mean"])
    selected_pipeline = build_model_pipeline(X_train, candidates[selected_name])
    return selected_name, selected_pipeline, score_card


def build_feature_schema(df: pd.DataFrame) -> dict[str, Any]:
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_summary = {}
    for col in numeric_features:
        s = pd.to_numeric(df[col], errors="coerce")
        numeric_summary[col] = {
            "min": float(s.min()) if not s.dropna().empty else None,
            "max": float(s.max()) if not s.dropna().empty else None,
            "median": float(s.median()) if not s.dropna().empty else None,
        }

    categorical_summary = {}
    for col in categorical_features:
        top_values = (
            df[col].astype(str).fillna("NA").value_counts().head(20).index.tolist()
        )
        categorical_summary[col] = {
            "top_values": top_values,
        }

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "dtypes": dtypes,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    }


def validate_training_input(df: pd.DataFrame, target: str) -> None:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in data.")
    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df[target].isna().all():
        raise ValueError("Target column contains only missing values.")

    if not pd.api.types.is_numeric_dtype(df[target]):
        converted = pd.to_numeric(df[target], errors="coerce")
        if converted.isna().all():
            raise ValueError("Target column must be numeric for regression training.")
        df[target] = converted

    if len(df.columns) < 2:
        raise ValueError("Dataset must include at least one feature and one target column.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a house price prediction model.")
    parser.add_argument("--data", required=True, help="Path to CSV training data")
    parser.add_argument("--target", required=True, help="Target column name in CSV")
    parser.add_argument(
        "--model-out",
        default="artifacts/house_price_model.joblib",
        help="Where to save trained model",
    )
    parser.add_argument(
        "--report-out",
        default="artifacts/training_report.json",
        help="Where to save JSON training report",
    )
    parser.add_argument(
        "--model-version",
        default="1.0.0",
        help="Semantic version for trained model metadata",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    df = pd.read_csv(data_path)
    validate_training_input(df, args.target)

    y = df[args.target]
    X = df.drop(columns=[args.target])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    if args.cv_folds < 3:
        raise ValueError("--cv-folds must be at least 3 for robust evaluation.")

    selected_model_name, model, cv_summary = evaluate_candidates(
        X_train=X_train,
        y_train=y_train,
        random_state=args.random_state,
        cv_folds=args.cv_folds,
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = r2_score(y_test, preds)

    feature_schema = build_feature_schema(X)

    payload = {
        "model": model,
        "feature_columns": X.columns.tolist(),
        "target_column": args.target,
        "feature_schema": feature_schema,
        "metadata": {
            "model_name": f"house-price-{selected_model_name}",
            "model_version": args.model_version,
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "cv_folds": int(args.cv_folds),
            "selected_model": selected_model_name,
            "candidate_models": list(cv_summary.keys()),
        },
        "metrics": {
            "mae": float(mae),
            "rmse": rmse,
            "r2": float(r2),
        },
        "cross_validation": cv_summary,
    }

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_out)

    report_out = Path(args.report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model_path": str(model_out),
        "data_path": str(data_path),
        "target_column": args.target,
        "metadata": payload["metadata"],
        "metrics": payload["metrics"],
        "cross_validation": payload["cross_validation"],
        "features": {
            "total": len(X.columns),
            "numeric": len(feature_schema["numeric_features"]),
            "categorical": len(feature_schema["categorical_features"]),
        },
    }
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Selected model: {selected_model_name}")
    print(f"Saved model to: {model_out}")
    print(f"Saved report to: {report_out}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")


if __name__ == "__main__":
    main()
