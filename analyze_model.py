import argparse
import json
import platform
import warnings
from pathlib import Path
from typing import Any

import joblib
import sklearn


warnings.filterwarnings("ignore")


def _safe_get_attr(obj: Any, attr: str) -> Any:
    try:
        return getattr(obj, attr, None)
    except Exception:
        return None


def analyze_artifact(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    loaded = joblib.load(path)
    result: dict[str, Any] = {
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "runtime": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
        },
    }

    if isinstance(loaded, dict) and "model" in loaded:
        model = loaded.get("model")
        result["artifact_type"] = "dictionary_payload"
        result["payload_keys"] = sorted(loaded.keys())
        result["metadata"] = loaded.get("metadata")
        result["metrics"] = loaded.get("metrics")
        result["target_column"] = loaded.get("target_column")
        result["feature_count"] = len(loaded.get("feature_columns", []))
        result["feature_columns"] = loaded.get("feature_columns", [])
        result["feature_schema"] = loaded.get("feature_schema")
    else:
        model = loaded
        result["artifact_type"] = "raw_model_object"

    result["model_class"] = model.__class__.__name__
    result["model_module"] = model.__class__.__module__

    model_attrs = {
        "fit_intercept": _safe_get_attr(model, "fit_intercept"),
        "n_features_in_": _safe_get_attr(model, "n_features_in_"),
        "feature_names_in_": _safe_get_attr(model, "feature_names_in_"),
        "coef_": _safe_get_attr(model, "coef_"),
        "intercept_": _safe_get_attr(model, "intercept_"),
    }

    is_fitted = model_attrs["coef_"] is not None and model_attrs["intercept_"] is not None
    result["is_fitted"] = bool(is_fitted)
    result["model_attributes"] = model_attrs

    if isinstance(result["model_attributes"]["coef_"], (list, tuple)):
        result["coefficient_count"] = len(result["model_attributes"]["coef_"])

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a serialized model artifact.")
    parser.add_argument("--model", required=True, help="Path to .joblib or .pkl model")
    parser.add_argument(
        "--output",
        default="artifacts/model_analysis.json",
        help="Where to save analysis JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    output_path = Path(args.output)

    analysis = analyze_artifact(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2, default=str), encoding="utf-8")

    print(f"Analysis saved to: {output_path}")
    print(json.dumps(analysis, indent=2, default=str))


if __name__ == "__main__":
    main()
