# Dataset

Place `diabetes_risk.csv` in `raw/`. A copy from the local Downloads/archive.zip
is included locally; the original archive is unchanged. Raw CSV files are ignored
by Git until their original Kaggle source and redistribution license are verified.

15,000 synthetic rows; 17 predictors after excluding patient_id; target diabetes_risk
has Low (9,000), Moderate (3,750), and High (2,250) labels. Missing values occur in
smoking_status (472), alcohol_consumption (3,788), and income_bracket (463).

The archive includes a generator using age, BMI, family history, HbA1c, fasting
blood sugar, interactions and random noise to create the labels. This is a study
of simulated classification, not a validated clinical screening model.

Before submission, add the exact Kaggle URL, author, license, dataset version and
download date here, and confirm the instructor accepts synthetic data and that
the dataset meets the assignment's trending-dataset requirement.
