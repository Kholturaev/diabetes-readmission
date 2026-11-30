import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from utils import (AMBER, INK, MIST, PLOT_TEMPLATE, TEAL, build_preprocessor, load_clean, load_json,
                   metrics_at, model_features, page_setup)

page_setup("Model lab", "🧪")
st.title("Model lab")
st.markdown("Train a model yourself on a sample of patients and see how the settings change the results. "
            "This is for experimenting; the final model was tuned with cross-validation in the notebook.")

df = load_clean()
cfg = load_json("feature_config.json", folder="processed")

if "runs" not in st.session_state:
    st.session_state.runs = []

model_name = st.selectbox("Model", ["Logistic Regression", "Random Forest", "XGBoost"])

with st.form("train"):
    c1, c2, c3 = st.columns(3)
    sample_size = c1.select_slider("Patients to use", [5000, 10000, 20000, 30000], value=10000)
    weighted = c2.toggle("Use class weights", value=True,
                         help="Gives readmitted patients more weight during training. "
                              "Turn it off to see what happens with a 9% minority class.")
    threshold = c3.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01)

    st.markdown("**Hyperparameters**")
    h1, h2, h3 = st.columns(3)
    if model_name == "Logistic Regression":
        C = h1.select_slider("C (inverse regularisation strength)", [0.001, 0.01, 0.1, 1.0, 10.0], value=0.1)
    elif model_name == "Random Forest":
        n_trees = h1.slider("Number of trees", 50, 200, 100, 25)
        depth = h2.slider("Maximum depth", 2, 16, 10)
        leaf = h3.slider("Minimum patients per leaf", 1, 50, 20)
    else:
        n_rounds = h1.slider("Boosting rounds", 50, 400, 200, 50)
        lr = h2.select_slider("Learning rate", [0.02, 0.05, 0.1, 0.2], value=0.05)
        depth = h3.slider("Maximum depth", 2, 8, 4)

    submitted = st.form_submit_button("Train model", type="primary")

if submitted:
    frac = min(1.0, sample_size / len(df))
    sample = df.groupby("readmit_30", group_keys=False).sample(frac=frac, random_state=42)
    X = model_features(sample, cfg)
    y = sample["readmit_30"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()

    if model_name == "Logistic Regression":
        model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced" if weighted else None)
        settings = f"C={C}"
    elif model_name == "Random Forest":
        model = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, min_samples_leaf=leaf,
                                       class_weight="balanced_subsample" if weighted else None,
                                       n_jobs=-1, random_state=42)
        settings = f"trees={n_trees}, depth={depth}, leaf={leaf}"
    else:
        model = XGBClassifier(n_estimators=n_rounds, learning_rate=lr, max_depth=depth, subsample=0.85,
                              colsample_bytree=0.7, tree_method="hist", eval_metric="aucpr",
                              scale_pos_weight=pos_weight if weighted else 1.0, n_jobs=2, random_state=42)
        settings = f"rounds={n_rounds}, lr={lr}, depth={depth}"

    pipe = Pipeline([("prep", build_preprocessor(cfg)), ("model", model)])
    with st.spinner(f"Training {model_name} on {len(X_tr):,} patients…"):
        start = time.time()
        pipe.fit(X_tr, y_tr)
        seconds = time.time() - start
    proba = pipe.predict_proba(X_te)[:, 1]
    m = metrics_at(y_te, proba, threshold)

    st.session_state.runs.append({"Model": model_name, "Settings": settings,
                                  "Class weights": "on" if weighted else "off", "Patients": sample_size,
                                  "Threshold": threshold, "Recall": m["Recall (TPR)"],
                                  "Precision": m["Precision"], "ROC-AUC": m["ROC-AUC"],
                                  "PR-AUC": m["PR-AUC"], "Seconds": seconds})
    st.session_state.last = {"m": m, "y": y_te.to_numpy(), "proba": proba, "name": model_name,
                             "seconds": seconds, "n_test": len(y_te)}

if "last" in st.session_state:
    last = st.session_state.last
    m = last["m"]
    st.success(f"{last['name']} trained in {last['seconds']:.1f} s and tested on {last['n_test']:,} held-out patients.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall", f"{m['Recall (TPR)']:.2f}", help="Share of readmitted patients the model flagged")
    k2.metric("Precision", f"{m['Precision']:.2f}", help="Share of flagged patients who were readmitted")
    k3.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}", help="0.5 = random guessing")
    k4.metric("PR-AUC", f"{m['PR-AUC']:.3f}", help="Random guessing scores about 0.09")

    left, mid, right = st.columns(3)
    cm = m["cm"]
    fig = px.imshow(cm, text_auto=True, color_continuous_scale=[MIST, TEAL], template=PLOT_TEMPLATE,
                    x=["Predicted: not readmitted", "Predicted: readmitted"],
                    y=["Actual: not readmitted", "Actual: readmitted"])
    fig.update_layout(coloraxis_showscale=False, title="Confusion matrix", height=340,
                      margin=dict(l=10, r=10, t=40, b=10))
    left.plotly_chart(fig, width="stretch")

    fpr, tpr, _ = roc_curve(last["y"], last["proba"])
    fig = go.Figure([go.Scatter(x=fpr, y=tpr, line_color=AMBER, name="model"),
                     go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=INK), name="random")])
    fig.update_layout(template=PLOT_TEMPLATE, title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="Recall", height=340, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    mid.plotly_chart(fig, width="stretch")

    prec, rec, _ = precision_recall_curve(last["y"], last["proba"])
    fig = go.Figure([go.Scatter(x=rec, y=prec, line_color=AMBER, name="model")])
    fig.add_hline(y=last["y"].mean(), line_dash="dash", line_color=INK)
    fig.update_layout(template=PLOT_TEMPLATE, title="Precision–recall curve", xaxis_title="Recall",
                      yaxis_title="Precision", height=340, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    right.plotly_chart(fig, width="stretch")

if st.session_state.runs:
    st.subheader("Your runs")
    runs = pd.DataFrame(st.session_state.runs)
    st.dataframe(runs.style.format({"Threshold": "{:.2f}", "Recall": "{:.3f}", "Precision": "{:.3f}",
                                    "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Seconds": "{:.1f}"}),
                 hide_index=True, width="stretch")
    if st.button("Clear runs"):
        st.session_state.runs = []
        st.session_state.pop("last", None)
        st.rerun()
else:
    st.info("Choose a model and settings above, then select **Train model**. "
            "Try training once with class weights and once without to see the effect on recall.")
