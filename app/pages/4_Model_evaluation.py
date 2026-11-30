import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)

from utils import (AMBER, INK, MIST, MODEL_COLORS, PLOT_TEMPLATE, SLATE, TEAL, load_csv, load_json,
                   metrics_at, page_setup)

page_setup("Model evaluation", "📊")
meta = load_json("model_metadata.json")
comparison = load_csv("model_comparison.csv", index_col=0)
cv_summary = load_csv("cv_summary.csv", index_col=0)
val_pred = load_csv("val_predictions.csv")
test_pred = load_csv("test_predictions.csv")
importance = load_csv("permutation_importance.csv")
fair_race = load_csv("fairness_race.csv", index_col=0)
fair_gender = load_csv("fairness_gender.csv", index_col=0)
MODELS = [c for c in ["Logistic Regression", "Random Forest", "XGBoost"] if c in val_pred.columns]

st.title("Model evaluation")
st.markdown(f"Three models were tuned with 5-fold cross-validation, compared on a validation set, and the best "
            f"one, **{meta['model_name']}**, was scored once on a separate test set.")

t = meta["test_metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Decision threshold", f"{meta['threshold']:.2f}")
c2.metric("Recall (test)", f"{t['TPR (recall)']:.3f}")
c3.metric("Precision (test)", f"{t['precision']:.3f}")
c4.metric("ROC-AUC (test)", f"{t['ROC-AUC']:.3f}")
c5.metric("PR-AUC (test)", f"{t['PR-AUC']:.3f}", help="Random guessing scores about 0.09")

tab_compare, tab_curves, tab_threshold, tab_importance, tab_fair = st.tabs(
    ["Model comparison", "ROC and PR curves", "Threshold explorer", "Feature importance", "Fairness"])

with tab_compare:
    st.markdown("**Validation set, each model at its own tuned threshold**")
    st.dataframe(comparison.round(3), width="stretch")
    st.markdown("**Cross-validation on the training set**")
    show = cv_summary[["cv_pr_auc", "cv_pr_auc_std", "train_pr_auc", "fit_minutes"]].astype(float)
    show["overfit_gap"] = show["train_pr_auc"] - show["cv_pr_auc"]
    st.dataframe(show.round(4), width="stretch")
    st.caption("A large gap between training and cross-validation scores means a model has partly memorised "
               "the training patients.")

with tab_curves:
    which = st.radio("Data", ["Validation set", "Test set"], horizontal=True)
    preds = val_pred if which == "Validation set" else test_pred
    y = preds["y_true"]
    left, right = st.columns(2)
    roc = go.Figure()
    pr = go.Figure()
    for name in MODELS:
        fpr, tpr, _ = roc_curve(y, preds[name])
        roc.add_scatter(x=fpr, y=tpr, name=f"{name} ({roc_auc_score(y, preds[name]):.3f})",
                        line_color=MODEL_COLORS[name])
        prec, rec, _ = precision_recall_curve(y, preds[name])
        pr.add_scatter(x=rec, y=prec, name=f"{name} ({average_precision_score(y, preds[name]):.3f})",
                       line_color=MODEL_COLORS[name])
    roc.add_scatter(x=[0, 1], y=[0, 1], name="random guessing", line=dict(dash="dash", color="grey"))
    pr.add_hline(y=y.mean(), line_dash="dash", line_color="grey",
                 annotation_text=f"random guessing ({y.mean():.3f})")
    roc.update_layout(template=PLOT_TEMPLATE, title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="Recall", height=420, legend=dict(y=0.05, x=0.45))
    pr.update_layout(template=PLOT_TEMPLATE, title="Precision–recall curve", xaxis_title="Recall",
                     yaxis_title="Precision", height=420, legend=dict(y=0.95, x=0.45))
    left.plotly_chart(roc, width="stretch")
    right.plotly_chart(pr, width="stretch")

with tab_threshold:
    st.markdown("Move the threshold to see the trade-off between catching readmissions and raising false alarms. "
                "This uses the **validation set**, the same data the threshold was chosen on; the test set is "
                "kept for the final score only.")
    left, right = st.columns([1, 2])
    name = left.selectbox("Model", MODELS, index=MODELS.index(meta["model_name"]) if meta["model_name"] in MODELS else 0)
    thr = left.slider("Threshold", 0.05, 0.95, float(meta["threshold"]), 0.01)
    m = metrics_at(val_pred["y_true"], val_pred[name], thr)
    total = int(m["cm"].sum())
    left.metric("Patients flagged", f"{m['flagged_share']:.0%}")
    left.metric("Readmissions caught (recall)", f"{m['Recall (TPR)']:.0%}")
    left.metric("Flagged patients who were readmitted (precision)", f"{m['Precision']:.0%}")
    tn, fp, fn, tp = m["cm"].ravel()
    left.markdown(f"Out of **{total:,}** validation patients: **{tp:,}** readmissions caught, "
                  f"**{fn:,}** missed, **{fp:,}** false alarms.")

    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    rows = [{k: v for k, v in metrics_at(val_pred["y_true"], val_pred[name], g).items() if k != "cm"} | {"threshold": g}
            for g in grid]
    curve = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_scatter(x=curve["threshold"], y=curve["Recall (TPR)"], name="Recall", line_color=AMBER)
    fig.add_scatter(x=curve["threshold"], y=curve["Precision"], name="Precision", line_color=SLATE)
    fig.add_scatter(x=curve["threshold"], y=curve["F2"], name="F2", line=dict(color=INK, width=3))
    fig.add_vline(x=thr, line_dash="dash", line_color=TEAL, annotation_text="your threshold")
    if name == meta["model_name"]:
        fig.add_vline(x=meta["threshold"], line_dash="dot", line_color="grey", annotation_text="chosen",
                      annotation_position="bottom right")
    fig.update_layout(template=PLOT_TEMPLATE, xaxis_title="Decision threshold", yaxis_title="Score",
                      height=420, legend=dict(orientation="h", y=1.1))
    right.plotly_chart(fig, width="stretch")
    right.caption("The threshold was chosen by maximising F2, which weights recall twice as much as precision: "
                  "missing a patient who will be readmitted costs more than an unnecessary follow-up call.")

with tab_importance:
    top = importance.head(15).iloc[::-1]
    fig = px.bar(top, x="importance_mean", y="feature", orientation="h", error_x="importance_std",
                 template=PLOT_TEMPLATE, color_discrete_sequence=[TEAL],
                 labels={"importance_mean": "Drop in validation PR-AUC when shuffled", "feature": ""})
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Permutation importance: each column is shuffled in turn and the loss in PR-AUC is measured. "
               "Related columns, such as inpatient visits and total visits, share credit.")

with tab_fair:
    st.markdown("Test-set performance of the final model for each group, at the chosen threshold. "
                "Rates for groups with few readmitted patients are unreliable.")
    for title, table in [("By race", fair_race), ("By gender", fair_gender)]:
        st.markdown(f"**{title}**")
        left, right = st.columns([2, 3])
        left.dataframe(table.round(3), width="stretch")
        long = table[["recall", "precision", "false_positive_rate"]].reset_index().melt(
            id_vars=table.index.name or "index", var_name="metric", value_name="value")
        fig = px.bar(long, x=table.index.name or "index", y="value", color="metric", barmode="group",
                     template=PLOT_TEMPLATE, color_discrete_sequence=[AMBER, SLATE, INK],
                     labels={"value": "", (table.index.name or "index"): ""})
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
        right.plotly_chart(fig, width="stretch")
