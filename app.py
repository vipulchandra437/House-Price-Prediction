from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from analyze_model import analyze_artifact


st.set_page_config(
    page_title="House Price Intelligence Studio",
    page_icon="HI",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    :root {
        --ink: #1a212c;
        --muted: #5e6978;
        --paper: #f4f6f8;
        --panel: #fcf9f3;
        --card: rgba(255, 252, 245, 0.88);
        --stroke: rgba(23, 32, 45, 0.15);
        --brand: #b04f19;
        --brand-deep: #8c3e16;
        --accent: #1a7f64;
    }

    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        background:
            radial-gradient(circle at 5% 10%, #fef7e8 0%, rgba(254, 247, 232, 0) 42%),
            radial-gradient(circle at 92% 18%, #e5efe9 0%, rgba(229, 239, 233, 0) 40%),
            linear-gradient(165deg, #f4f6f8 0%, #ebf0f2 40%, #ece7dc 100%);
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
    }

    .block-container {
        padding-top: 1.2rem;
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(125deg, rgba(176, 79, 25, 0.16), rgba(26, 33, 44, 0.08));
        border: 1px solid rgba(176, 79, 25, 0.26);
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
        animation: riseIn 500ms ease-out;
    }

    .hero::after {
        content: "";
        position: absolute;
        top: -30px;
        right: -30px;
        width: 140px;
        height: 140px;
        border-radius: 999px;
        border: 1px solid rgba(176, 79, 25, 0.28);
        background: radial-gradient(circle, rgba(176, 79, 25, 0.2), rgba(176, 79, 25, 0));
    }

    .hero {
        box-shadow: 0 8px 30px rgba(20, 24, 31, 0.08);
    }

    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }

    .hero p {
        margin: 0;
        color: var(--muted);
    }

    .section-card {
        border: 1px solid var(--stroke);
        background: var(--card);
        border-radius: 14px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.8rem;
        animation: riseIn 420ms ease-out;
        backdrop-filter: blur(4px);
    }

    .kpi {
        border: 1px solid var(--stroke);
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.55), rgba(255, 249, 238, 0.8));
        border-radius: 12px;
        padding: 0.8rem 0.95rem;
        box-shadow: 0 4px 14px rgba(24, 28, 35, 0.04);
        animation: riseIn 650ms ease-out;
    }

    .kpi-label {
        color: var(--muted);
        font-size: 0.84rem;
    }

    .kpi-value {
        color: var(--ink);
        font-size: 1.24rem;
        font-weight: 800;
    }

    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.58rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-left: 0.4rem;
    }

    .status-good {
        color: #0b694e;
        background: rgba(26, 127, 100, 0.16);
        border: 1px solid rgba(26, 127, 100, 0.28);
    }

    .status-mid {
        color: #8a5313;
        background: rgba(176, 79, 25, 0.15);
        border: 1px solid rgba(176, 79, 25, 0.3);
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(23, 32, 45, 0.14);
    }

    .stButton>button {
        border-radius: 11px;
        border: none;
        background: linear-gradient(122deg, var(--brand-deep), var(--brand));
        color: #fff9f3;
        font-weight: 700;
        padding: 0.45rem 1rem;
        transition: all 140ms ease;
    }

    .stButton>button:hover {
        transform: translateY(-1px);
        filter: saturate(112%);
    }

    @keyframes riseIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (max-width: 768px) {
        .hero h1 {
            font-size: 1.55rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_payload(model_path: str) -> dict[str, Any]:
    payload = joblib.load(model_path)
    if not isinstance(payload, dict):
        raise ValueError("Expected dictionary payload. Train with train_model.py")
    if "model" not in payload or "feature_columns" not in payload:
        raise ValueError("Invalid payload format. Missing required keys.")
    return payload


def align_for_inference(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    X = df.copy()
    missing_cols = []
    for col in feature_columns:
        if col not in X.columns:
            X[col] = np.nan
            missing_cols.append(col)
    extra_cols = [c for c in X.columns if c not in feature_columns]
    X = X[feature_columns]
    return X, missing_cols, extra_cols


def format_money(value: float) -> str:
    return f"${value:,.2f}"


def quality_badge(r2_value: Any) -> str:
    if isinstance(r2_value, (int, float)):
        if r2_value >= 0.9:
            return "<span class='status-pill status-good'>Excellent fit</span>"
        if r2_value >= 0.75:
            return "<span class='status-pill status-good'>Strong fit</span>"
        if r2_value >= 0.5:
            return "<span class='status-pill status-mid'>Moderate fit</span>"
    return "<span class='status-pill status-mid'>Needs tuning</span>"


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>House Price Intelligence Studio</h1>
            <p>Enterprise-ready valuation workspace with schema governance, batch scoring, and legacy artifact diagnostics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    render_header()

    st.sidebar.header("Model Settings")
    model_path = st.sidebar.text_input(
        "Model artifact path",
        value="artifacts/house_price_model.joblib",
        help="Path to model generated by train_model.py",
    )
    st.sidebar.caption("Use a model artifact produced by train_model.py for best compatibility.")

    model_file = Path(model_path)
    if not model_file.exists():
        st.warning("Model artifact not found yet. Train model first or fix path.")

    tabs = st.tabs(["Executive Dashboard", "Single Valuation", "Batch Operations", "Artifact Lab"])

    with tabs[0]:
        st.subheader("Executive Dashboard")
        if model_file.exists():
            payload = load_payload(str(model_file))
            metrics = payload.get("metrics", {})
            metadata = payload.get("metadata", {})
            schema = payload.get("feature_schema", {})
            feature_count = len(payload.get("feature_columns", []))
            r2_value = metrics.get("r2")

            st.markdown("<div class='section-card'>Model KPI Snapshot</div>", unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)
            c1.markdown(
                f"<div class='kpi'><div class='kpi-label'>R2</div><div class='kpi-value'>{metrics.get('r2', 'NA')}</div></div>",
                unsafe_allow_html=True,
            )
            c2.markdown(
                f"<div class='kpi'><div class='kpi-label'>RMSE</div><div class='kpi-value'>{metrics.get('rmse', 'NA')}</div></div>",
                unsafe_allow_html=True,
            )
            c3.markdown(
                f"<div class='kpi'><div class='kpi-label'>MAE</div><div class='kpi-value'>{metrics.get('mae', 'NA')}</div></div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                f"<div class='section-card'>Model quality indicator {quality_badge(r2_value)}</div>",
                unsafe_allow_html=True,
            )

            meta_col, schema_col = st.columns([1.1, 1.3])
            with meta_col:
                st.markdown("#### Training Metadata")
                st.json(metadata)

            with schema_col:
                st.markdown("#### Feature Footprint")
                feature_summary = pd.DataFrame(
                    {
                        "group": ["Numeric", "Categorical"],
                        "count": [
                            len(schema.get("numeric_features", [])),
                            len(schema.get("categorical_features", [])),
                        ],
                    }
                )
                st.bar_chart(feature_summary.set_index("group"))
                st.caption(f"Total modeled features: {feature_count}")

    with tabs[1]:
        st.subheader("Single Valuation")
        if model_file.exists():
            payload = load_payload(str(model_file))
            model = payload["model"]
            features = payload["feature_columns"]
            schema = payload.get("feature_schema", {})

            values: dict[str, Any] = {}
            num_set = set(schema.get("numeric_features", []))
            cat_summary = schema.get("categorical_summary", {})
            num_summary = schema.get("numeric_summary", {})

            col_left, col_right = st.columns(2)
            for idx, feature in enumerate(features):
                target_col = col_left if idx % 2 == 0 else col_right
                if feature in num_set:
                    median = num_summary.get(feature, {}).get("median")
                    default_value = float(median) if median is not None else 0.0
                    values[feature] = target_col.number_input(feature, value=default_value)
                else:
                    options = cat_summary.get(feature, {}).get("top_values", [])
                    if options:
                        values[feature] = target_col.selectbox(feature, options=options)
                    else:
                        values[feature] = target_col.text_input(feature, value="")

            if st.button("Predict House Price"):
                sample = pd.DataFrame([values])
                pred = model.predict(sample)[0]
                st.markdown("<div class='section-card'>Valuation Result</div>", unsafe_allow_html=True)
                k1, k2, k3 = st.columns(3)
                k1.metric("Predicted price", format_money(float(pred)))
                k2.metric("Input features", len(features))
                k3.metric("Model version", payload.get("metadata", {}).get("model_version", "NA"))

                confidence_note = payload.get("metrics", {}).get("r2")
                if isinstance(confidence_note, (int, float)):
                    st.info(f"Model fit context: R2 = {confidence_note:.4f}")

    with tabs[2]:
        st.subheader("Batch Operations")
        if model_file.exists():
            payload = load_payload(str(model_file))
            model = payload["model"]
            features = payload["feature_columns"]

            uploaded = st.file_uploader("Upload CSV for batch scoring", type=["csv"])
            if uploaded is not None:
                raw_df = pd.read_csv(uploaded)
                X, missing_cols, extra_cols = align_for_inference(raw_df, features)
                preds = model.predict(X)

                out = raw_df.copy()
                out["predicted_price"] = preds

                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", len(out))
                c2.metric("Missing columns filled", len(missing_cols))
                c3.metric("Extra columns ignored", len(extra_cols))

                stats = pd.DataFrame(
                    {
                        "metric": ["Min", "Mean", "Max"],
                        "value": [
                            float(np.min(preds)) if len(preds) else 0.0,
                            float(np.mean(preds)) if len(preds) else 0.0,
                            float(np.max(preds)) if len(preds) else 0.0,
                        ],
                    }
                )
                st.markdown("#### Prediction Distribution Snapshot")
                st.bar_chart(stats.set_index("metric"))

                st.dataframe(out.head(20), use_container_width=True)
                st.download_button(
                    "Download predictions.csv",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )

                if missing_cols:
                    st.warning(f"Missing model columns auto-filled: {missing_cols}")
                if extra_cols:
                    st.info(f"Columns ignored by model schema: {extra_cols}")

    with tabs[3]:
        st.subheader("Artifact Lab")
        pkl_path = st.text_input("Path to existing pkl", value="House Price Prediction.pkl")
        if st.button("Run PKL Analysis"):
            path = Path(pkl_path)
            if not path.exists():
                st.error("File not found.")
            else:
                analysis = analyze_artifact(path)
                st.markdown("<div class='section-card'>Legacy Artifact Report</div>", unsafe_allow_html=True)
                st.json(analysis)
                if not analysis.get("is_fitted", False):
                    st.warning("Model appears unfitted and cannot provide valid predictions yet.")
                else:
                    st.success("Artifact appears fitted and ready for inference checks.")


if __name__ == "__main__":
    main()
