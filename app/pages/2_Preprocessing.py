import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split

from utils import (AMBER, INK, PLOT_TEMPLATE, SLATE, TEAL, load_clean, load_csv, load_json,
                   load_raw, page_setup)

page_setup("Preprocessing", "🧹")
st.title("How the data was prepared")
st.markdown("Each step fixes a problem found while exploring the raw data. "
            "Steps that learn from the data (scaling, encoding) were fitted on the training set only.")

log = load_csv("cleaning_log.csv", folder="processed")
cfg = load_json("feature_config.json", folder="processed")
clean = load_clean()

tab_rows, tab_missing, tab_cols, tab_features, tab_transform, tab_split = st.tabs(
    ["Rows removed", "Missing values", "Columns dropped", "New features", "Scaling", "Train / validation / test"])

# ---- Row funnel ------------------------------------------------------------------------------------
with tab_rows:
    fig = go.Figure(go.Funnel(y=log["step"], x=log["rows_after"], marker_color=TEAL,
                              textinfo="value+percent initial"))
    fig.update_layout(template=PLOT_TEMPLATE, height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        """
        - **One encounter per patient.** The same patient often appeared several times. Repeat visits are not
          independent, and splitting them across training and test data would make test scores too optimistic.
          Each patient's first encounter was kept; prior visits are still recorded in the visit-count columns.
        - **Patients who died or went to hospice.** Readmission is impossible or not a meaningful outcome for them.
        - **Invalid gender.** Three rows recorded as "Unknown/Invalid" were removed rather than guessed.
        """
    )

# ---- Missing values in the raw file ------------------------------------------------------------------
with tab_missing:
    raw = load_raw()
    miss = (raw.isna().mean() * 100).round(2)
    miss = miss[miss > 0].sort_values()
    fig = px.bar(miss, orientation="h", template=PLOT_TEMPLATE, color_discrete_sequence=[AMBER],
                 labels={"value": "% of encounters missing", "index": ""})
    fig.add_vline(x=40, line_dash="dash", line_color=INK)
    fig.update_layout(showlegend=False, height=320, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        """
        | Column | Missing | Decision |
        |---|---|---|
        | `weight` | ~97% | Dropped: almost empty |
        | `medical_specialty` | ~49% | Kept, with an explicit "Unknown" category, because it is informative |
        | `payer_code` | ~40% | Dropped: heavily missing, weak link to readmission, and a possible proxy for income |
        | `race` | ~2% | "Unknown" category: guessing a person's ethnicity would be inappropriate |
        | Diagnosis codes | ≤1.4% | Grouped as "Missing" |

        Admission and discharge descriptions also contained disguised missing values such as "NULL" and
        "Not Mapped"; these were merged into "Unknown".
        """
    )

# ---- Dropped columns ---------------------------------------------------------------------------------
with tab_cols:
    dropped = pd.DataFrame([
        ("weight", "About 97% missing"),
        ("payer_code", "About 40% missing; weak signal; fairness risk"),
        ("encounter_id, patient_nbr", "Identifiers with no medical meaning"),
        ("readmitted", "The original target; keeping it would leak the answer"),
        ("admission/discharge ID codes", "Replaced by their text descriptions"),
        ("age (bracket)", "Replaced by a numeric age"),
        ("diag_1, diag_2, diag_3", "Replaced by disease groups"),
    ] + [(m, "Near-constant medication (at least 99% 'No' in training data)") for m in cfg["near_constant_dropped"]],
        columns=["Column", "Reason"])
    st.dataframe(dropped, hide_index=True, width="stretch")

# ---- Feature engineering ---------------------------------------------------------------------------
with tab_features:
    st.markdown(
        """
        | New feature | How it is made |
        |---|---|
        | `age_num` | Midpoint of the age bracket, e.g. [70-80) becomes 75 |
        | `diag_1_group` … `diag_3_group` | Around 700 ICD-9 codes grouped into 9 disease groups |
        | `total_visits` | Outpatient + emergency + inpatient visits in the previous year |
        | `n_meds_used` | Number of diabetes medications prescribed |
        | `n_meds_changed` | Number of medications whose dose went up or down |
        """
    )
    rates = (clean.groupby("diag_1_group")["readmit_30"].agg(rate="mean", patients="size")
             .reset_index().sort_values("rate"))
    rates["rate_pct"] = rates["rate"] * 100
    fig = px.bar(rates, x="rate_pct", y="diag_1_group", orientation="h", template=PLOT_TEMPLATE,
                 color_discrete_sequence=[TEAL], hover_data={"patients": ":,"},
                 labels={"rate_pct": "Readmitted within 30 days (%)", "diag_1_group": "Primary diagnosis group"})
    fig.add_vline(x=clean["readmit_30"].mean() * 100, line_dash="dash", line_color=AMBER)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

# ---- Log + scaling demo -----------------------------------------------------------------------------
with tab_transform:
    feature = st.selectbox("Feature", cfg["skewed_counts"] + cfg["numeric"])
    raw_vals = clean[feature].astype(float)
    use_log = feature in cfg["skewed_counts"]
    transformed = np.log1p(raw_vals) if use_log else raw_vals
    transformed = (transformed - transformed.mean()) / transformed.std()
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(raw_vals, nbins=30, template=PLOT_TEMPLATE, color_discrete_sequence=[SLATE],
                                   title="Original values").update_layout(showlegend=False),
                      width="stretch")
    right.plotly_chart(px.histogram(transformed, nbins=30, template=PLOT_TEMPLATE, color_discrete_sequence=[TEAL],
                                    title=("log(1 + x), then standardised" if use_log else "Standardised"))
                       .update_layout(showlegend=False), width="stretch")
    st.caption("Standardising gives mean 0 and standard deviation 1, so no feature dominates Logistic Regression "
               "because of its units. The skewed visit counts are log-transformed first to compress extreme values "
               "instead of deleting them. Tree models do not need scaling.")

# ---- Split -----------------------------------------------------------------------------------------
with tab_split:
    y = clean["readmit_30"]
    X = clean.drop(columns=["readmit_30", "outcome"])
    rs = cfg.get("random_state", 42)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=rs)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15 / 0.85,
                                                      stratify=y_temp, random_state=rs)
    split = pd.DataFrame({"Set": ["Training", "Validation", "Test"],
                          "Patients": [len(y_train), len(y_val), len(y_test)],
                          "Readmitted (%)": [y_train.mean() * 100, y_val.mean() * 100, y_test.mean() * 100],
                          "Used for": ["Fitting models and cross-validated tuning",
                                       "Comparing models and choosing the threshold",
                                       "One final, honest score"]}).round(2)
    st.dataframe(split, hide_index=True, width="stretch")
    st.caption("The split is stratified, so all three sets keep the same readmission rate.")
