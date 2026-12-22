"""Interactive travel-mode prediction demo.

Run with:
    streamlit run app/streamlit_app.py

Loads a trained pipeline, lets the user describe a traveller + trip, then
shows model scores and local SHAP contributions for the selected v1 model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.travel_mode import config  # noqa: E402

st.set_page_config(page_title="Travel Mode Predictor", page_icon="🚗", layout="wide")

FRIENDLY = {
    "profile": "Profile only (who the traveller is)",
    "pretrip": "Historical pretrip (includes diary distance and sequence)",
    "all": "All features (includes leakage – for comparison)",
}


@st.cache_resource
def load_bundle(feature_set: str):
    path = config.MODELS_DIR / f"best_model_{feature_set}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def numeric_widget(col: str, spec: dict):
    lo, mid, hi = spec["min"], spec["median"], spec["max"]
    step = 1.0 if (hi - lo) > 20 else 0.1
    return st.slider(col, float(lo), float(hi), float(mid), step=step)


def explain_prediction(bundle, X_row: pd.DataFrame, pred_idx: int):
    """Return a DataFrame of top SHAP contributions for the predicted class."""
    import shap

    pre = bundle["pipeline"].named_steps["preprocess"]
    model = bundle["pipeline"].named_steps["model"]
    Xt = pre.transform(X_row)
    names = list(pre.get_feature_names_out())

    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(Xt))

    if values.ndim == 3:
        if values.shape[-1] == len(names):  # (classes, 1, features)
            contrib = values[pred_idx, 0, :]
        else:  # (1, features, classes)
            contrib = values[0, :, pred_idx]
    else:
        contrib = values[0, :]

    return (
        pd.DataFrame({"feature": names, "contribution": contrib})
        .assign(abs_c=lambda d: d["contribution"].abs())
        .sort_values("abs_c", ascending=False)
        .head(12)
        .drop(columns="abs_c")
        .reset_index(drop=True)
    )


st.title("🚗 VISTA Travel Mode Predictor")
st.caption(
    "Explore a historical trip-level model for VISTA travellers. Scores are uncalibrated. "
    "The pretrip model uses recorded distance and trip sequence, which may be unknown before departure."
)

feature_set = st.sidebar.selectbox(
    "Model / feature set",
    options=list(config.FEATURE_SETS),
    index=config.FEATURE_SETS.index("pretrip"),
    format_func=lambda fs: FRIENDLY.get(fs, fs),
)

bundle = load_bundle(feature_set)
if bundle is None:
    st.error(
        "No trained model found. Run `python -m src.travel_mode.train --experiment` first."
    )
    st.stop()

st.sidebar.markdown(f"**Best model:** {bundle['model_name']}")
schema = bundle["schema"]

st.subheader("Describe the traveller and trip")
inputs: dict = {}
cols = st.columns(3)

all_fields = bundle["numeric"] + bundle["categorical"]
for i, field in enumerate(all_fields):
    with cols[i % 3]:
        if field in bundle["numeric"]:
            inputs[field] = numeric_widget(field, schema["numeric"][field])
        else:
            options = schema["categorical"][field]
            inputs[field] = st.selectbox(field, options)

X_row = pd.DataFrame([inputs])[bundle["numeric"] + bundle["categorical"]]

if st.button("Predict travel mode", type="primary"):
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(X_row)[0]
    classes = bundle["class_names"]
    pred_idx = int(np.argmax(proba))
    pred_label = classes[pred_idx]

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"### Predicted mode: **{pred_label}**")
        proba_df = (
            pd.DataFrame({"mode": classes, "probability": proba})
            .sort_values("probability", ascending=False)
            .set_index("mode")
        )
        st.bar_chart(proba_df)
    with right:
        st.markdown("### Local SHAP contributions")
        try:
            contrib = explain_prediction(bundle, X_row, pred_idx)
            contrib = contrib.set_index("feature")
            st.bar_chart(contrib)
            st.caption(
                "Positive values favour the selected class in this v1 model. "
                "Negative values push against it. These associations do not establish cause and effect."
            )
        except Exception:  # pragma: no cover
            st.info("SHAP is unavailable for this model or package version.")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: VISTA 2023–24 (Victorian Integrated Survey of Travel and Activity)."
)
