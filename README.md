# Synthetic Diabetes Risk: Naive Bayes and Logistic Regression

Academic comparison of Categorical Naive Bayes and multinomial Logistic Regression.
Start with **[REVIEWER_GUIDE.md](REVIEWER_GUIDE.md)** or **[the Arabic guide](HOW_TO_RUN_AR.md)**.

[Open training notebook in Colab](https://colab.research.google.com/github/shadenimreizeiq/diabetes-risk-nb-lr/blob/master/notebooks/Diabetes_NB_LR_Colab.ipynb)
| [Download ready reviewer ZIP](https://github.com/shadenimreizeiq/diabetes-risk-nb-lr/raw/refs/heads/master/dist/diabetes-risk-reviewer.zip)
| [Full local evaluation diagnostics](https://github.com/shadenimreizeiq/diabetes-risk-nb-lr/raw/refs/heads/master/dist/diabetes-risk-local-results.zip)

## Quick prediction without the dataset

Install Python **3.13.14**, then:

```text
git clone https://github.com/shadenimreizeiq/diabetes-risk-nb-lr.git
cd diabetes-risk-nb-lr
python review.py setup
.review-venv\Scripts\python.exe review.py predict
```

On Linux/macOS, use `.review-venv/bin/python` for the final command. On Windows,
`RUN_PREDICTION.cmd` performs setup on first use and keeps the output visible.
Both trained pipelines, their metadata and checksums are included in the repository.
For full training, use Colab or `review.py reproduce` as described in the guide.
The notebook downloads and verifies the exact Kaggle version-1 CSV. It does not
publish or submit anything.

## Evaluation and reproducibility

The guide separates saved-model prediction from isolated training reproduction. The
reviewer launcher does not change the frozen training implementation or its tag.
The user-approved methodology is in `protocol/protocol-v1.docx`; executable choices
are in `protocol/config.json`. See `DATA_SOURCE_STATUS.md` for the newly inspected
Kaggle page, displayed license and verified source hash; Trending eligibility
and the instructor checklist remain open. The labels are synthetic; this is not a clinical model.

## Project layout

```text
main.py                         inspect / prepare / check / train / predict
example_input.json              five-feature example for saved-model inference
src/pipelines.py                fold-local preprocessing and deterministic selection
src/reproducibility.py          data hashes, preserved IDs/order and saved folds
src/evaluation.py               six nested-CV experiments, metrics, plots, primary refits
src/predict.py                  validated inference with saved pipelines
src/analyze_features.py         historical exploratory feature analysis
protocol/                      approved document, config, manifest, IDs and folds
tests/                         behavioral and toy end-to-end verification
data/raw/diabetes_risk.csv      original local dataset, excluded from Git pending license
outputs/quick/                 historical tree results and original split assignments
outputs/feature_analysis/      historical exploratory NB/LR results
outputs/nested_v1/             final protocol evaluation and detailed search diagnostics
models/protocol-v1/             two saved primary pipelines and metadata
reports/                       human-readable evaluation report
legacy/                        archived earlier tree-model source and summary
```

## Environment and commands

Python 3.13 is configured in `.venv`. Install from `requirements-lock.txt` to reproduce
the frozen environment; `requirements.txt` lists direct dependencies. No GPU is needed.

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --prepare
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py --check
```

`--prepare` computes hashes, ordered development IDs, all folds and installed versions;
it does not fit models. Once prepared, it verifies existing artifacts instead of
regenerating them. Preserve `outputs/quick/split_assignments.csv`. A byte-identical
snapshot is tracked under `protocol/` so its original provenance is explicit.
On a fresh checkout, restore that snapshot to the original path before checking:

```powershell
New-Item -ItemType Directory -Force outputs/quick
New-Item -ItemType Directory -Force reports
Copy-Item protocol/split_assignments.csv outputs/quick/split_assignments.csv
```

Also obtain the exact original CSV from its verified source and place it at the
documented data path; the manifest checks its bytes. Hash-bearing tracked artifacts
are marked binary in `.gitattributes` to preserve their bytes across Git checkouts.

Before the first final run, commit the approved document, configuration, code and
manifest and tag that commit `protocol-v1`. The training command refuses to start
without that tag at HEAD, unchanged tracked files, matching inputs and versions.
Do not move the tag to disguise later changes; document protocol amendments.

```powershell
.\.venv\Scripts\python.exe main.py --train
.\.venv\Scripts\python.exe main.py --predict example_input.json
```

PyCharm configurations: **Inspect Dataset**, **Verify Frozen Setup**, and
**Frozen NB-LR Evaluation**. A run is complete only when
`outputs/nested_v1/status.json` says `complete`. Existing results are not overwritten.

## Methodology

Preserve the original 12,000-record development membership and original CSV order.
Exclude the previously evaluated 3,000 records from all new model fits and metrics.
Use five shared stratified outer folds (seed 42) and three shared inner folds (seed 43).
Tune solely on macro OvR ROC-AUC. All imputation, encoding, scaling and binning are
fit within the appropriate fold. An absolute AUC tolerance of 0.001 selects among
near-best eligible candidates using the protocol's preferences.

The main comparison uses age, BMI, family history, fasting blood sugar and HbA1c.
Naive Bayes uses quantile bins and categorical likelihoods; continuous LR uses
standardized numerical values and one-hot categorical inputs. Binned-input LR is a
secondary sensitivity experiment. All three pipelines run on five and 17 features
for six combinations. Secondary results do not change the main panel or define a winner.

Candidate counts are 16 for NB, 8 for continuous LR and 32 for binned LR. Fits with
convergence warnings or non-finite scores are ineligible. Duplicate-edge bin merging
is recorded and is not itself disqualifying. No grid is extended after results.

Report per-fold and mean AUC with descriptive sample SD, per-class ROC/AUC, paired
fold differences, accuracy against majority prediction, log loss against training
priors, and confusion matrices. ROC figures pool predictions from different outer
models and are illustrative. No confidence interval or significance claim is made.
Selection tables are distinct from outer performance estimates.

Only primary five-feature NB and continuous LR receive final three-fold selection
on all development records and a full-development refit for inference. AUC reflects
ranking, not calibrated probabilities. Correlated features, differing preprocessing,
script-informed feature choice, previous exploration and synthetic labels limit
interpretation. Nested CV cannot undo previous knowledge of these records.

## Inference and submission

Use only the locally generated joblib files. JSON inputs require exactly the five
specified fields; family history must match an allowed category. Unsupported inputs
are rejected and out-of-training-range numbers produce warnings. Predictions return
the actual saved class order, probability estimates and the synthetic-data label.

The public source repository is https://github.com/shadenimreizeiq/diabetes-risk-nb-lr.
The ready reviewer ZIP includes saved models, metadata, source, an offline frozen
Git bundle and local/Colab verification reports. Only the two approved final
synthetic-data models and their metadata/checksums are tracked; raw data and other
generated artifacts remain ignored. The original protocol-v1 tag is unchanged.
`dist/diabetes-risk-local-results.zip` is explicitly a backup of the original local
evaluation, independently reproduced on Colab. It is not a downloaded Colab ZIP.
Checksums are in `dist/SHA256SUMS.txt`. To rebuild the ready package from Git source:
`python tools/build_package.py`. Add `--include-local-results` only when the complete
original `outputs/nested_v1` directory is present.
See DATA_SOURCE_STATUS.md for the unresolved dataset provenance and course checks.
Generated diagnostics are in outputs; preserve them alongside the report.
