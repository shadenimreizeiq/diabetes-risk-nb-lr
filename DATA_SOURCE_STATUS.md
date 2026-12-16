# Dataset provenance status

Local original: `data/raw/diabetes_risk.csv`, 15,000 records, 17 predictors,
identifier `patient_id`, target `diabetes_risk` (Low, Moderate, High).
The original local download was `Downloads/archive.zip`.
The data are synthetic; labels are simulated.

Primary Kaggle page inspected in the browser on 2026-12-16:
https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction

The browser-rendered primary page identifies the uploader as Mansi Aggarwal and
displays CC0: Public Domain (https://creativecommons.org/publicdomain/zero/1.0/).
It explicitly identifies the data as synthetic, lists 15,000 records and 19 total
columns, and lists both diabetes_risk.csv and generate_dataset.py, matching the
local archive's structure. Its visible first records match the local data preview.
The text-only web extractor had returned no readable metadata; the rendered page
provided the verification. On 2026-12-16, a fresh Colab download using Kaggle's
`kagglehub.dataset_download` of version 1 of this dataset, file `diabetes_risk.csv`,
was SHA-256 matched to the preserved local original (hash below).
Dataset source, uploader, displayed CC0 license and exact-byte match are verified.
Class Trending eligibility remains open. Recent activity/votes do not prove
membership of the Trending list.

Original CSV SHA-256:
`486045ab6920ab071e1f3588c790b3d49c5c8d1abeebf341fea4177050389210`.

The class reservation was completed by the student, according to the conversation.
Its contents and instructor acceptance have not been independently verified.
