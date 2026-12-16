# Dataset

Source: https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction
Uploader: Mansi Aggarwal. Dataset version: 1. Displayed license: CC0 Public Domain.
The page/license and a fresh source download were verified on 2026-12-16.
The original local download date was not recorded; no earlier date is inferred.

The Colab notebook downloads the version-1 CSV and verifies its SHA-256. For local
training, place that exact `diabetes_risk.csv` in `raw/`. The original local copy
came from Downloads/archive.zip. The raw CSV remains intentionally excluded from
Git; prediction with the supplied saved models does not require it.

Expected CSV SHA-256:
`486045ab6920ab071e1f3588c790b3d49c5c8d1abeebf341fea4177050389210`.
See ../DATA_SOURCE_STATUS.md for provenance evidence and ../PROJECT_STATUS.md for
current verification/course status.

15,000 synthetic rows; 17 predictors after excluding patient_id; target diabetes_risk
has Low (9,000), Moderate (3,750), and High (2,250) labels. Missing values occur in
smoking_status (472), alcohol_consumption (3,788), and income_bracket (463).

The archive includes a generator using age, BMI, family history, HbA1c, fasting
blood sugar, interactions and random noise to create the labels. This is a study
of simulated classification, not a validated clinical screening model.

Trending eligibility remains unverified. Class reservation is reported complete
by the student. The instructor checklist from the frozen protocol remains
unconfirmed; source/license verification is not proof of course eligibility.
