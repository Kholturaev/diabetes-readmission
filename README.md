# Predicting 30-Day Hospital Readmission of Diabetic Patients

An end-to-end machine learning project that predicts whether a diabetic patient will be readmitted to hospital within 30 days of discharge, so that follow-up care can be targeted at the patients most at risk.

**Live app:** https://diabetes-readmission-12247.streamlit.app/

> The app is hosted on Streamlit Community Cloud, which puts apps to sleep after a period without visitors. If you see a "wake up" button, click it and wait about a minute.

---

## Project overview

|                     |                                                                                 |
| ------------------- | ------------------------------------------------------------------------------- |
| **Problem**         | Binary classification: readmitted within 30 days (1) or not (0)                 |
| **Data**            | Diabetes 130-US Hospitals for Years 1999–2008, UCI Machine Learning Repository  |
| **Size**            | 101,766 encounters → 69,970 patients after cleaning (one encounter per patient) |
| **Class balance**   | 8.97% readmitted within 30 days                                                 |
| **Models compared** | Logistic Regression, Random Forest, XGBoost                                     |
| **Final model**     | XGBoost with class weighting, decision threshold 0.47                           |

### Results on the held-out test set (10,496 patients)

| Metric    | Score | 95% bootstrap CI |
| --------- | ----- | ---------------- |
| ROC-AUC   | 0.645 | 0.626 – 0.665    |
| PR-AUC    | 0.180 | 0.160 – 0.203    |
| Recall    | 0.616 | 0.584 – 0.650    |
| Precision | 0.129 |                  |

Random guessing scores a PR-AUC of about 0.09, so the model ranks patients roughly twice as well as chance. The threshold was chosen on the validation set by maximising F2, which weights recall twice as heavily as precision, because missing a patient who will be readmitted is more costly than an unnecessary follow-up call.

---

## Repository structure

```
diabetes-readmission/
├── app/                          Streamlit multi-page application
│   ├── Home.py                   Entry point (overview)
│   ├── utils.py                  Shared loading, metrics and preprocessing code
│   ├── pages/                    Data explorer, Preprocessing, Model lab,
│   │                             Model evaluation, Risk predictor
│   ├── model/                    Final pipeline (final_model.joblib) and result tables
│   └── requirements.txt          Pinned dependencies for deployment
├── data/
│   ├── raw/                      Original UCI files (diabetic_data.csv, IDs_mapping.csv)
│   └── processed/                Cleaned data, cleaning log, feature configuration
├── notebooks/
│   └── diabetes_readmission.ipynb   Full analysis: load, EDA, preparation, training, evaluation
├── reports/figures/              Charts produced by the notebook
├── .streamlit/config.toml        App theme
├── pyproject.toml                Project dependencies
├── uv.lock                       Exact locked versions of every dependency
├── requirements.txt              Full dependency list (pip alternative)
└── LICENSE                       MIT licence
```

`models/` (the three tuned models from cross-validation) is created when the notebook runs and is not committed because of its size. Only the final pipeline is committed, in `app/model/`.

---

## Setup

### Option 1: uv (recommended, uses the lock file)

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Kholturaev/diabetes-readmission.git
cd diabetes-readmission
uv sync
```

`uv sync` creates a `.venv` with the exact versions recorded in `uv.lock`.

### Option 2: pip

```bash
git clone https://github.com/Kholturaev/diabetes-readmission.git
cd diabetes-readmission
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the project

### Notebook

```bash
uv run jupyter notebook
```

Open `notebooks/diabetes_readmission.ipynb` and run all cells. The notebook:

1. loads the encounter data and joins the ID-mapping tables,
2. explores the data,
3. cleans it and engineers features,
4. tunes three models with stratified 5-fold cross-validation,
5. evaluates them, selects the final model and saves it to `app/model/`.

Section D (model training) takes roughly 15–30 minutes on a laptop CPU. The tuned models are saved to `models/`, so Section E can be re-run without retraining: run Sections A–C, then run Section E onwards.

### Streamlit app

```bash
uv run streamlit run app/Home.py
```

The app opens at http://localhost:8501. It reads the files produced by the notebook in `data/processed/` and `app/model/`; it does not need the notebook to be running.

---

## Reproducibility notes

- **Python version:** developed with Python 3.10. The deployed app runs on Python 3.11, the lowest version offered by Streamlit Community Cloud, with identical pinned library versions, so the saved model behaves the same.
- **Locked dependencies:** `uv.lock` records the exact version of every package; `app/requirements.txt` pins the versions needed by the app.
- **Fixed random seed:** `RANDOM_STATE = 42` is used for every split, cross-validation fold and model.
- **No data leakage:** each patient appears only once; all preprocessing that learns from data is fitted on the training set only, inside a scikit-learn pipeline; the test set is used once, at the end.

---

## Data source and licence

Strack, B., DeShazo, J.P., Gennings, C., Olmo, J.L., Ventura, S., Cios, K.J. and Clore, J.N. (2014) 'Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records', _BioMed Research International_, 2014, 781670.

Dataset: [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository, licensed under CC BY 4.0.

---

## Limitations

- The data covers 1999–2008. Diagnosis coding (ICD-9 has since been replaced by ICD-10) and diabetes treatment have changed, so the model would need retraining on current data before any real use.
- Performance is modest: readmission depends on factors this dataset does not record, such as social support, laboratory values and care after discharge.
- Fairness was checked by race and gender. The largest groups have similar recall, but small groups have too few readmitted patients for reliable conclusions.

**This is an educational project for a university Machine Learning module. It is not a medical device and must not be used for clinical decisions.**

---

## Licence

Code released under the [MIT Licence](LICENSE).
