import plotly.express as px
import streamlit as st

from utils import AMBER, CLASS_COLORS, PLOT_TEMPLATE, TEAL, load_clean, page_setup

page_setup("Data explorer", "🔎")
df = load_clean()

st.title("Data explorer")
st.markdown("Filter the cleaned patient data and see how readmission rates change across groups.")

# ---- Filters -------------------------------------------------------------------------------
with st.sidebar:
    st.header("Filter patients")
    age_min, age_max = st.slider("Age", 0, 100, (0, 100), step=10)
    genders = st.multiselect("Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
    races = st.multiselect("Race", sorted(df["race"].unique()), default=sorted(df["race"].unique()))
    adm_types = st.multiselect("Admission type", sorted(df["admission_type_desc"].unique()),
                               default=sorted(df["admission_type_desc"].unique()))

mask = (df["age_num"].between(age_min, age_max) & df["gender"].isin(genders)
        & df["race"].isin(races) & df["admission_type_desc"].isin(adm_types))
view = df[mask]

if view.empty:
    st.warning("No patients match these filters. Widen the age range or select more groups in the sidebar.")
    st.stop()

overall_rate = df["readmit_30"].mean()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients", f"{len(view):,}", f"{len(view) / len(df):.0%} of all")
c2.metric("Readmitted within 30 days", f"{view['readmit_30'].mean():.1%}",
          f"{(view['readmit_30'].mean() - overall_rate) * 100:+.1f} pts vs all", delta_color="inverse")
c3.metric("Average stay", f"{view['time_in_hospital'].mean():.1f} days")
c4.metric("Average medications", f"{view['num_medications'].mean():.1f}")

tab_groups, tab_dist, tab_corr, tab_table = st.tabs(
    ["Readmission by group", "Distributions", "Correlations", "Data table"])

# ---- Readmission rate by a chosen category ---------------------------------------------------
GROUP_OPTIONS = {
    "Discharge destination": "discharge_disposition_desc",
    "Primary diagnosis group": "diag_1_group",
    "Age": "age_num",
    "Admission type": "admission_type_desc",
    "Admission source": "admission_source_desc",
    "A1C test result": "A1Cresult",
    "Insulin": "insulin",
    "Race": "race",
    "Gender": "gender",
    "Medical specialty": "medical_specialty",
}
with tab_groups:
    left, right = st.columns([1, 3])
    label = left.selectbox("Compare by", list(GROUP_OPTIONS))
    min_n = left.number_input("Hide groups with fewer patients than", 0, 5000, 100, step=50)
    col = GROUP_OPTIONS[label]
    rates = (view.groupby(col)["readmit_30"].agg(rate="mean", patients="size").reset_index())
    rates = rates[rates["patients"] >= min_n].sort_values("rate")
    rates["rate_pct"] = rates["rate"] * 100
    rates[col] = rates[col].astype(str)
    fig = px.bar(rates, x="rate_pct", y=col, orientation="h", template=PLOT_TEMPLATE,
                 hover_data={"patients": ":,", "rate_pct": ":.1f"},
                 labels={"rate_pct": "Readmitted within 30 days (%)", col: label},
                 color_discrete_sequence=[TEAL])
    fig.add_vline(x=overall_rate * 100, line_dash="dash", line_color=AMBER,
                  annotation_text=f"all patients {overall_rate:.1%}", annotation_position="top")
    fig.update_layout(height=max(320, 32 * len(rates)), margin=dict(l=10, r=10, t=40, b=10))
    right.plotly_chart(fig, width="stretch")

# ---- Distribution of a numeric feature by outcome --------------------------------------------
NUMERIC = {
    "Prior inpatient visits": "number_inpatient",
    "Prior emergency visits": "number_emergency",
    "Prior outpatient visits": "number_outpatient",
    "Total prior visits": "total_visits",
    "Days in hospital": "time_in_hospital",
    "Lab procedures": "num_lab_procedures",
    "Procedures": "num_procedures",
    "Medications": "num_medications",
    "Diagnoses recorded": "number_diagnoses",
    "Diabetes medications used": "n_meds_used",
}
with tab_dist:
    left, right = st.columns([1, 3])
    num_label = left.selectbox("Feature", list(NUMERIC))
    normalise = left.toggle("Show as % within each outcome", value=True,
                            help="Readmitted patients are only about 9% of the data, so raw counts hide their shape.")
    num_col = NUMERIC[num_label]
    fig = px.histogram(view, x=num_col, color="outcome", barmode="overlay", template=PLOT_TEMPLATE,
                       histnorm="percent" if normalise else None, opacity=0.65,
                       color_discrete_map=CLASS_COLORS, labels={num_col: num_label, "outcome": ""})
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
    right.plotly_chart(fig, width="stretch")
    summary = view.groupby("outcome")[num_col].agg(["mean", "median", "std"]).round(2)
    right.dataframe(summary, width="stretch")

# ---- Correlation heatmap ---------------------------------------------------------------------
with tab_corr:
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                      help="Spearman suits the skewed visit counts better; Pearson measures linear relationships only.")
    corr_cols = list(NUMERIC.values()) + ["readmit_30"]
    corr = view[corr_cols].corr(method=method).round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto", template=PLOT_TEMPLATE)
    fig.update_layout(height=600, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

# ---- Raw table ---------------------------------------------------------------------------------
with tab_table:
    st.dataframe(view.drop(columns="outcome").head(500), width="stretch")
    st.caption(f"Showing the first 500 of {len(view):,} filtered patients.")
    st.download_button("Download filtered data as CSV", view.drop(columns="outcome").to_csv(index=False),
                       file_name="filtered_patients.csv", mime="text/csv")
