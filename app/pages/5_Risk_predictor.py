import numpy as np
import pandas as pd
import streamlit as st

from utils import AMBER, MED_COLS, TEAL, load_clean, load_csv, load_json, load_model, page_setup

page_setup("Risk predictor", "🩺")
meta = load_json("model_metadata.json")
model = load_model()
clean = load_clean()
test_pred = load_csv("test_predictions.csv")
importance = load_csv("permutation_importance.csv")
opts = meta["categorical_options"]
ranges = meta["numeric_ranges"]
THRESHOLD = meta["threshold"]
KEPT_MEDS = [m for m in MED_COLS if m in opts]


def mode(col):
    return clean[col].mode().iloc[0]


def pick(label, col, help=None):
    choices = opts[col]
    default = str(mode(col))
    return st.selectbox(label, choices, index=choices.index(default) if default in choices else 0, help=help)


def count_input(label, col, help=None):
    r = ranges[col]
    return st.number_input(label, int(r["min"]), int(r["max"]), int(r["median"]), help=help)


st.title("Readmission risk predictor")
st.markdown("Enter a patient's details at discharge. The model compares them with patients it has learned from "
            "and returns a risk score.")

AGE_BRACKETS = [f"{a}–{a + 10}" for a in range(0, 100, 10)]

with st.form("patient"):
    st.subheader("Patient")
    a1, a2, a3 = st.columns(3)
    with a1:
        age_label = st.selectbox("Age", AGE_BRACKETS, index=7)
    with a2:
        gender = pick("Gender", "gender")
    with a3:
        race = pick("Race", "race")

    st.subheader("This hospital stay")
    s1, s2, s3 = st.columns(3)
    with s1:
        admission_type = pick("Admission type", "admission_type_desc")
        admission_source = pick("Admitted from", "admission_source_desc")
        discharge = pick("Discharged to", "discharge_disposition_desc",
                         help="The strongest single predictor in this model.")
    with s2:
        specialty = pick("Admitting specialty", "medical_specialty")
        time_in_hospital = count_input("Days in hospital", "time_in_hospital")
        num_lab = count_input("Lab procedures", "num_lab_procedures")
    with s3:
        num_proc = count_input("Other procedures", "num_procedures")
        num_meds = count_input("Medications given", "num_medications")
        n_diag = count_input("Diagnoses recorded", "number_diagnoses")

    st.subheader("Previous year")
    p1, p2, p3 = st.columns(3)
    with p1:
        inpatient = count_input("Inpatient admissions", "number_inpatient",
                                help="The strongest numeric predictor: prior admissions signal ongoing problems.")
    with p2:
        emergency = count_input("Emergency visits", "number_emergency")
    with p3:
        outpatient = count_input("Outpatient visits", "number_outpatient")

    st.subheader("Diagnoses, tests and medication")
    d1, d2, d3 = st.columns(3)
    with d1:
        diag1 = pick("Primary diagnosis", "diag_1_group")
        diag2 = pick("Secondary diagnosis", "diag_2_group")
        diag3 = pick("Additional diagnosis", "diag_3_group")
    with d2:
        a1c = pick("A1C test result", "A1Cresult", help="'None' means the test was not taken.")
        glu = pick("Glucose serum test", "max_glu_serum", help="'None' means the test was not taken.")
        change = st.toggle("Diabetes medication changed during the stay")
    with d3:
        meds = {m: st.selectbox(m.capitalize(), opts[m], index=opts[m].index(str(mode(m))) if str(mode(m)) in opts[m] else 0)
                for m in KEPT_MEDS}

    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    n_used = sum(v != "No" for v in meds.values())
    row = {
        "race": race, "gender": gender, "medical_specialty": specialty,
        "admission_type_desc": admission_type, "discharge_disposition_desc": discharge,
        "admission_source_desc": admission_source,
        "time_in_hospital": time_in_hospital, "num_lab_procedures": num_lab, "num_procedures": num_proc,
        "num_medications": num_meds, "number_outpatient": outpatient, "number_emergency": emergency,
        "number_inpatient": inpatient, "number_diagnoses": n_diag,
        "max_glu_serum": glu, "A1Cresult": a1c, **meds,
        "change": int(change), "diabetesMed": int(n_used > 0),
        "diag_1_group": diag1, "diag_2_group": diag2, "diag_3_group": diag3,
        "age_num": int(age_label.split("–")[0]) + 5,
        "total_visits": outpatient + emergency + inpatient,
        "n_meds_used": n_used,
        "n_meds_changed": sum(v in ("Up", "Down") for v in meds.values()),
    }
    X = pd.DataFrame([row]).reindex(columns=meta["feature_columns"])
    score = float(model.predict_proba(X)[:, 1][0])

    ref = test_pred[meta["model_name"]].to_numpy()
    percentile = (ref < score).mean() * 100
    deciles = np.quantile(ref, np.linspace(0, 1, 11))
    bin_idx = int(np.clip(np.searchsorted(deciles, score, side="right") - 1, 0, 9))
    in_bin = (ref >= deciles[bin_idx]) & (ref <= deciles[bin_idx + 1])
    observed = test_pred.loc[in_bin, "y_true"].mean()

    flagged = score >= THRESHOLD
    color = AMBER if flagged else TEAL
    verdict = "Flag for follow-up after discharge" if flagged else "Routine discharge"
    st.markdown(
        f"""
        <div class="risk-card" style="--risk-color: {color};">
          <div class="score">{score:.2f}</div>
          <div class="verdict">{verdict}</div>
          <div class="detail">
            This score is higher than for <b>{percentile:.0f}%</b> of test patients. Among test patients with
            similar scores, <b>{observed:.0%}</b> were readmitted within 30 days, compared with
            <b>{test_pred['y_true'].mean():.0%}</b> of all patients. Patients are flagged when the score reaches
            <b>{THRESHOLD:.2f}</b>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("The score is a ranking, not a calibrated probability: the model was trained with class weights, "
               "which raises all scores. The observed rate for similar patients is the better guide to actual risk.")

    st.subheader("What the model relies on most")
    top = importance.head(5)
    st.markdown("\n".join(f"- **{r.feature}**" for r in top.itertuples()))
    st.caption("These are the most influential inputs across all patients (permutation importance), "
               "not an explanation of this individual prediction.")
else:
    st.info("Fill in the form and select **Estimate risk**. Fields start at the most common value in the data.")
