"""Shared helpers for every page of the app: paths, cached data loading, colours and metrics."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             fbeta_score, roc_auc_score, average_precision_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_DIR = APP_DIR / "model"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Colour meaning is fixed across the whole app: amber always means "readmitted / high risk".
INK = "#12343B"
TEAL = "#1F7A7A"
SLATE = "#5B8A8F"
MIST = "#EEF3F4"
AMBER = "#D98E04"
CLASS_COLORS = {"Not readmitted": SLATE, "Readmitted": AMBER}
MODEL_COLORS = {"Logistic Regression": SLATE, "Random Forest": INK, "XGBoost": AMBER}
PLOT_TEMPLATE = "simple_white"

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
            "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
            "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]

DISCLAIMER = ("Educational project for a university Machine Learning module. "
              "Not a medical device and not for clinical decisions.")


def page_setup(title: str, icon: str = "🏥") -> None:
    st.set_page_config(page_title=f"{title} · Readmission Risk", page_icon=icon, layout="wide")
    st.markdown(
        """
        <style>
        h1, h2, h3 { color: #12343B; letter-spacing: -0.01em; }
        div[data-testid="stMetricValue"] { color: #12343B; }
        .risk-card { border-left: 6px solid var(--risk-color); background: #F7FAFA;
                     padding: 1.4rem 1.6rem; border-radius: 4px; margin: 0.5rem 0 1rem 0; }
        .risk-card .score { font-size: 3.2rem; font-weight: 700; line-height: 1;
                            color: var(--risk-color); }
        .risk-card .verdict { font-size: 1.25rem; font-weight: 600; color: #12343B;
                              margin-top: 0.4rem; }
        .risk-card .detail { color: #3E5A60; margin-top: 0.6rem; max-width: 60ch; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption(DISCLAIMER)


@st.cache_data(show_spinner="Loading cleaned data…")
def load_clean() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "diabetes_clean.csv")
    df["outcome"] = np.where(df["readmit_30"] == 1, "Readmitted", "Not readmitted")
    return df


@st.cache_data(show_spinner="Loading raw data…")
def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "diabetic_data.csv", na_values=["?"],
                       keep_default_na=False, low_memory=False)


@st.cache_data
def load_csv(name: str, folder: str = "model", **kwargs) -> pd.DataFrame:
    base = MODEL_DIR if folder == "model" else PROCESSED_DIR
    return pd.read_csv(base / name, **kwargs)


@st.cache_data
def load_json(name: str, folder: str = "model") -> dict:
    base = MODEL_DIR if folder == "model" else PROCESSED_DIR
    with open(base / name) as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(MODEL_DIR / "final_model.joblib")


def metrics_at(y_true, proba, threshold: float) -> dict:
    """Threshold-dependent and threshold-free metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Recall (TPR)": tp / (tp + fn) if tp + fn else 0.0,
        "Specificity (TNR)": tn / (tn + fp) if tn + fp else 0.0,
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "F2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "flagged_share": pred.mean(),
        "cm": np.array([[tn, fp], [fn, tp]]),
    }


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """Same preprocessing as notebook section C.8."""
    count_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())])
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                  min_frequency=0.005, sparse_output=False))])
    return ColumnTransformer([("counts", count_pipe, cfg["skewed_counts"]),
                              ("num", num_pipe, cfg["numeric"]),
                              ("bin", "passthrough", cfg["binary"]),
                              ("cat", cat_pipe, cfg["categorical"])])


def model_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Columns the models use: everything except the target, helper columns and dropped medications."""
    drop = ["readmit_30", "outcome"] + cfg.get("near_constant_dropped", [])
    return df.drop(columns=[c for c in drop if c in df.columns])
