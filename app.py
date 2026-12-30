
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.title("Stock Prediction Lab")
#st.success("App.py is executing successfully!")

#st.write("Starting application diagnostics...")

import sklearn
import numpy
import scipy
import joblib
import sys

# st.subheader("Deployment Environment")

# st.write("Python:", sys.version)
# st.write("Scikit-learn:", sklearn.__version__)
# st.write("NumPy:", numpy.__version__)
# st.write("SciPy:", scipy.__version__)
# st.write("Joblib:", joblib.__version__)

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "AAPL_daily_raw.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "week11_day7_best_explainable_model.joblib"
)

IMPORTANCE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "week11_day7_permutation_importance.csv"
)

REQUIRED_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume"
]


# ==================================================
# 2. LOAD MODEL
# ==================================================

st.subheader("Deployment Environment")
st.write("Python:", sys.version)
st.write("Scikit-learn:", sklearn.__version__)
st.write("NumPy:", numpy.__version__)
st.write("SciPy:", scipy.__version__)
st.write("Joblib:", joblib.__version__)

@st.cache_resource
def load_model_package():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )


    package = joblib.load(MODEL_PATH)

    required_keys = [
        "model",
        "model_name",
        "feature_columns"
    ]

    missing = [
        key for key in required_keys
        if key not in package
    ]

    if missing:
        raise ValueError(
            f"Model package missing keys: {missing}"
        )

    return package


# ==================================================
# 3. LOAD HISTORICAL DATA
# ==================================================

@st.cache_data
def load_raw_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        index_col=0
    )

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    df.index = pd.to_datetime(
        df.index.astype(str).str.slice(0, 19),
        errors="raise"
    )

    df = df.sort_index()

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if df.empty:
        raise ValueError(
            "No valid historical observations found."
        )

    if (df["open"] <= 0).any():
        raise ValueError("Open prices must be positive.")

    if (df["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")

    return df


# ==================================================
# 4. FEATURE ENGINEERING
# ==================================================

def build_features(raw_df):

    features = pd.DataFrame(
        index=raw_df.index
    )

    features["return_1d"] = (
        raw_df["adj_close"].pct_change(1)
    )

    features["return_2d"] = (
        raw_df["adj_close"].pct_change(2)
    )

    features["return_5d"] = (
        raw_df["adj_close"].pct_change(5)
    )

    features["volatility_5d"] = (
        features["return_1d"].rolling(5).std()
    )

    features["volatility_20d"] = (
        features["return_1d"].rolling(20).std()
    )

    sma_5 = raw_df["adj_close"].rolling(5).mean()

    sma_20 = raw_df["adj_close"].rolling(20).mean()

    features["sma_5_ratio"] = (
        raw_df["adj_close"] / sma_5 - 1
    )

    features["sma_20_ratio"] = (
        raw_df["adj_close"] / sma_20 - 1
    )

    features["intraday_range"] = (
        (raw_df["high"] - raw_df["low"])
        / raw_df["open"]
    )

    features["volume_change"] = (
        raw_df["volume"].pct_change(1)
    )

    features["volume_ratio"] = (
        raw_df["volume"]
        / raw_df["volume"].rolling(20).mean()
    )

    return features.replace(
        [np.inf, -np.inf], np.nan
    )


# ==================================================
# 5. PREDICTION FUNCTION
# ==================================================

def predict_latest(raw_df, package):

    model = package["model"]

    expected_features = package["feature_columns"]

    features = build_features(raw_df)

    missing = [
        col for col in expected_features
        if col not in features.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    # Keep exactly the training feature order.
    features = features[expected_features]

    valid_features = features.dropna()

    if valid_features.empty:
        raise ValueError(
            "No valid feature observation available."
        )

    latest_features = valid_features.iloc[[-1]]

    if not np.isfinite(
        latest_features.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Latest features contain invalid values."
        )

    probabilities = model.predict_proba(
        latest_features
    )[0]

    if len(probabilities) != 2:
        raise ValueError(
            "Expected a binary classification model."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model returned invalid probabilities."
        )

    if not np.isclose(probabilities.sum(), 1.0):
        raise ValueError(
            "Probabilities do not sum to one."
        )

    positive_probability = float(probabilities[1])

    return {
        "date": latest_features.index[-1],
        "prediction": int(
            positive_probability >= 0.50
        ),
        "positive_probability": positive_probability,
        "negative_probability": float(probabilities[0]),
        "features": latest_features,
        "probabilities": probabilities
    }


# ==================================================
# 6. STREAMLIT DASHBOARD
# ==================================================

st.set_page_config(
    page_title="AAPL Stock Prediction Lab",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AAPL Stock Prediction Lab")

st.caption(
    "Machine-learning demonstration for historical "
    "AAPL price-direction classification."
)


try:

    # Load model and data
    package = load_model_package()

    data = load_raw_data()

    # Generate prediction
    result = predict_latest(data, package)

    # ----------------------------------------------
    # MODEL INFORMATION
    # ----------------------------------------------

    st.subheader("Model Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Model",
        package["model_name"]
    )

    col2.metric(
        "Experiment Seed",
        str(package.get("seed", "Unknown"))
    )

    col3.metric(
        "Feature Count",
        str(len(package["feature_columns"]))
    )

    st.divider()

    # ----------------------------------------------
    # LATEST PREDICTION
    # ----------------------------------------------

    st.subheader("Latest Prediction")

    direction = (
        "Positive Direction"
        if result["prediction"] == 1
        else "Negative Direction"
    )

    st.write(
        f"Observation Date: **{result['date'].date()}**"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Direction",
        direction
    )

    col2.metric(
        "Positive Probability",
        f"{result['positive_probability']:.2%}"
    )

    col3.metric(
        "Negative Probability",
        f"{result['negative_probability']:.2%}"
    )

    st.progress(
        result["positive_probability"]
    )

    st.caption(
        "Probabilities are model estimates, not guarantees "
        "or measures of investment confidence."
    )

    st.divider()

    # ----------------------------------------------
    # FEATURE VALUES
    # ----------------------------------------------

    st.subheader("Latest Model Input Features")

    display_features = (
        result["features"].T
        .rename(
            columns={
                result["features"].index[-1]: "Value"
            }
        )
    )

    st.dataframe(
        display_features,
        use_container_width=True
    )

    st.divider()

    # ----------------------------------------------
    # HISTORICAL PRICE CHART
    # ----------------------------------------------

    st.subheader("Historical AAPL Price")

    st.write(
        f"Dataset period: {data.index.min().date()} "
        f"to {data.index.max().date()}"
    )

    st.line_chart(
        data["adj_close"]
    )

    st.divider()

    # ----------------------------------------------
    # FEATURE IMPORTANCE
    # ----------------------------------------------

    st.subheader("Validation Feature Importance")

    if IMPORTANCE_PATH.exists():

        importance = pd.read_csv(
            IMPORTANCE_PATH
        )

        required_importance_columns = {
            "feature",
            "importance_mean"
        }

        if required_importance_columns.issubset(
            importance.columns
        ):

            importance = importance.sort_values(
                "importance_mean",
                ascending=False
            )

            st.bar_chart(
                importance.set_index("feature")[
                    "importance_mean"
                ]
            )

        else:
            st.warning(
                "Feature importance file has an unexpected format."
            )

    else:

        st.info(
            "Week 11 Day 7 feature importance report "
            "was not found."
        )

    st.divider()

    # ----------------------------------------------
    # MODEL LIMITATIONS
    # ----------------------------------------------

    st.subheader("Model Limitations")

    st.warning(
        """
        - Historical AAPL data only.
        - Historical relationships may change.
        - The model predicts direction, not return magnitude.
        - Transaction costs and slippage are not modeled.
        - This application is not validated for live trading.
        - The historical test period was examined in earlier
          project experiments.
        - This is not investment advice.
        """
    )


except Exception as exc:

    st.error(
        f"Application could not load: {exc}"
    )

    st.exception(exc)

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "deployment"
    / "AAPL_daily_inference.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "week11_day7_best_explainable_model.joblib"
)