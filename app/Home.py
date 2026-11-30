import streamlit as st

from utils import load_clean, load_csv, load_json, page_setup

page_setup("Overview")

clean = load_clean()
meta = load_json("model_metadata.json")
log = load_csv("cleaning_log.csv", folder="processed")
test = meta["test_metrics"]

st.title("Will this patient be back within 30 days?")
st.markdown(
    "This app estimates which diabetic patients are likely to be **readmitted to hospital "
    "within 30 days of discharge**, so that a discharge team can focus follow-up calls and "
    "appointments on the patients who need them most."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Hospital encounters in the source data", f"{int(log['rows_after'].iloc[0]):,}")
c2.metric("Patients after cleaning", f"{len(clean):,}")
c3.metric("Readmitted within 30 days", f"{clean['readmit_30'].mean():.1%}")
c4.metric(f"Readmissions caught by the model", f"{test['TPR (recall)']:.0%}",
          help="Recall on the held-out test set at the chosen decision threshold.")

st.divider()

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("How to use this app")
    st.markdown(
        """
        | Page | What you can do |
        |---|---|
        | **Data explorer** | Filter patients and compare readmission rates across groups |
        | **Preprocessing** | See how the raw data was cleaned, and why each step was needed |
        | **Model lab** | Train a model yourself on a sample of the data and watch the results change |
        | **Model evaluation** | Compare the three tuned models and explore the decision threshold |
        | **Risk predictor** | Enter a patient's details and get a readmission risk score |
        """
    )
with right:
    st.subheader("The data")
    st.markdown(
        "Diabetes 130-US Hospitals for Years 1999–2008, UCI Machine Learning Repository "
        "(Strack et al., 2014). Licence: CC BY 4.0."
    )
    st.markdown(
        f"Final model: **{meta['model_name']}**, decision threshold **{meta['threshold']:.2f}**. "
        f"On unseen test patients it reached ROC-AUC **{test['ROC-AUC']:.3f}** and "
        f"PR-AUC **{test['PR-AUC']:.3f}**, against **0.09** for random guessing."
    )

st.divider()
st.subheader("Limitations")
st.markdown(
    """
    - The data covers 1999–2008. Coding systems and diabetes treatment have changed since,
      so the model would need retraining on current data before any real use.
    - Performance is modest: readmission depends on many factors this dataset does not record,
      such as social support, laboratory results and what happens after discharge.
    - Fairness was checked by race and gender. The largest groups are treated similarly,
      but small groups have too few patients for reliable conclusions.
    """
)
