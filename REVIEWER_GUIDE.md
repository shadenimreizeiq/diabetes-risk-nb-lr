# Reviewer quick start

Two different tasks are supported: use the saved models, or reproduce training.
See [PROJECT_STATUS.md](PROJECT_STATUS.md) for current verification and course status.
The GitHub repository includes both saved models and verified checksums. Clone it
or download `dist/diabetes-risk-reviewer.zip`.
The reviewer ZIP contains source, saved pipelines and metadata, recorded results,
the approved protocol, and an offline Git bundle of the original frozen commit.
The raw CSV and a Python interpreter are not included. No command submits work.

## A. Use the saved models (no dataset needed)

1. Clone the repository or extract `diabetes-risk-reviewer.zip` into a new folder.
2. Install Python **3.13.14**, matching `protocol/manifest.json`.
3. In a terminal in the extracted folder, run:

```text
python review.py setup
```

This creates `.review-venv` and installs the pinned dependency lock from the package
index (internet required). It then checks package integrity, exact runtime versions
and inference with both saved pipelines. The notebook offers a separate interpreter
installation route for Colab; do not replace the frozen versions to silence errors.

On Windows:

```text
.review-venv\Scripts\python.exe review.py check
.review-venv\Scripts\python.exe review.py predict
.review-venv\Scripts\python.exe review.py predict --input example_input.json
```

On Linux/macOS, use `.review-venv/bin/python` instead.
On Windows, `RUN_PREDICTION.cmd` runs this setup on first use and then predicts,
leaving the window open so the output can be read. Python must already be on PATH.
The example contains age, BMI, family history, fasting blood sugar and HbA1c.
Edit a copy to try another record. Unsupported categories and missing/unexpected
fields are rejected. Out-of-training-range numeric inputs produce warnings.
The probability values are estimates for synthetic labels, not clinical risks.
Only load the supplied, verified model files; joblib deserialization executes code.

## B. Reproduce the entire training and evaluation

Install Git as well as the pinned environment. Obtain the exact original CSV
through the verified dataset source or directly from the student for review.
The separate local `diabetes-risk-training-data-local.zip` contains the preserved
original CSV and its provenance status; it has not been published or submitted.
Expected SHA-256:

```text
486045ab6920ab071e1f3588c790b3d49c5c8d1abeebf341fea4177050389210
```

Use a NEW workspace path. This command creates an independent checkout of
`protocol-v1`, restores the original split snapshot, verifies inputs and runs tests.
It does not train unless `--run` is supplied:

```text
.review-venv\Scripts\python.exe review.py reproduce --data "PATH\diabetes_risk.csv" --workspace "PATH\new-training-run" --run
```

Use absolute paths for `--data` and `--workspace`. The reviewer ZIP uses its offline
Git bundle. A Git checkout uses its local history; a GitHub source ZIP without
history retrieves the frozen tag from GitHub. No route moves the original tag.
Source commit:
`b6905b4746508ca81aa7764808d2f3205e120d51`.
Existing workspaces/results are refused rather than overwritten. An interrupted
run is not silently resumed: inspect its status, then choose a new workspace.

Successful completion creates `outputs/nested_v1/status.json` with `complete`,
30 outer-fold evaluations and six summary rows, figures, diagnostics and two final
models in `models/protocol-v1`. Final models are checked in a new prediction process.
The 3,000 previously examined records remain excluded. Shared 5 x 3 nested folds
compare the frozen grids; only main-five NB versus continuous LR is primary.
CPU is sufficient. Duration is measured on the actual runtime rather than promised.

Recorded reference macro OvR AUC (mean +/- descriptive fold SD):
NB 0.9113 +/- 0.0061; continuous LR 0.9191 +/- 0.0061.
These are previous results, not hard-coded training targets. Inspect numerical
differences across platforms rather than assuming exact bitwise identity.

## C. Colab

Upload `notebooks/Diabetes_NB_LR_Colab.ipynb` into Colab. Run cells individually.
The notebook downloads the public frozen source, creates a separate exact Python
environment, downloads and hash-checks the original Kaggle version-1 CSV (or accepts
a local upload), verifies inputs, and gates training behind
`START_FULL_TRAINING = True`. Download its results before the runtime disappears.
It never submits work or pushes commits. A complete cloud run and independent OOF
audit passed on 2026-12-16; see `reports/colab_verification.json` and
`reports/COLAB_NOTES.md`. The measured training duration was 6.49 minutes on that
runtime, not a guarantee for other machines. The resulting ZIP exists in Colab;
its automatic download to the student's computer was not confirmed.

## Scope and remaining external checks

The source and recorded reports are already on the student's personal GitHub:
https://github.com/shadenimreizeiq/diabetes-risk-nb-lr
The student approved publication of runnable packaging changes on 2026-12-16.
Validation reports retain publication/submission status at the time of each check;
repository publication is separate from submitting the university assignment.
No data, model or methodological change is made by this packaging layer.
The primary Kaggle page, displayed CC0 license and exact SHA-256 match of a fresh
Kaggle version-1 download are documented in `DATA_SOURCE_STATUS.md`. Trending
eligibility remains open. The student reports the class reservation is completed.
The instructor checklist remains to be confirmed. Do not treat packaging success
as evidence that those external course requirements have been satisfied.

The target is synthetic and ordinal; this is an academic ML comparison, not a
clinical system. Macro OvR AUC is a ranking metric, not accuracy or calibration.
