# Current project status — 2026-12-16

This page is the current status reference. The frozen protocol and original run
receipts record what was known before evaluation; their historical open-item lists
must not be read as the present publication or verification status.

| Item | Current status | Evidence |
| --- | --- | --- |
| Primary comparison | Categorical NB versus continuous multinomial LR, five shared features | protocol/config.json |
| Local evaluation | Complete; independently reproduced in a fresh environment | reports/reviewer_validation.json |
| Colab evaluation | Complete; 11 tests passed, six combinations, 30 outer folds, 72,000 OOF records checked | reports/colab_verification.json |
| Saved models | Both final pipelines, metadata and checksums included in Git | models/protocol-v1/ |
| GitHub publication | Published under shadenimreizeiq/diabetes-risk-nb-lr | README.md and dist/ |
| Kaggle source and license | Mansi Aggarwal; version 1; displayed CC0 license verified | DATA_SOURCE_STATUS.md |
| Exact dataset match | Fresh Kaggle CSV matches original SHA-256 | DATA_SOURCE_STATUS.md |
| Class reservation | Completed according to the student's report; not independently checked | Conversation report |
| Trending eligibility | Not independently verified; recent votes/activity do not establish eligibility | Requires confirmation against the course requirement |
| Instructor checklist | No confirmation recorded for the checklist in the frozen protocol | protocol/protocol-v1.docx |
| Colab results ZIP download | ZIP created and checksum recorded; transfer to this computer remains unconfirmed after browser-tool disconnection | reports/colab_verification.json |
| Local results backup | Complete local run archive, explicitly identified as local rather than a Colab download | dist/diabetes-risk-local-results.zip |
| University submission | No new submission authorized by the publication/documentation work | Publication is separate from Eclass submission |

Primary mean macro OvR ROC-AUC +/- descriptive fold SD: NB 0.9113 +/- 0.0061;
LR 0.9191 +/- 0.0061. No significance claim or clinical validity is asserted.

## Choose the correct entry point

- Prediction without raw data: `python review.py setup`, then use the created
  interpreter to run `review.py predict` or `review.py check`.
- Full reproduction: follow REVIEWER_GUIDE.md, using `review.py reproduce` with
  the exact CSV and a new workspace, or use the Colab notebook from README.md.
- The low-level `main.py --train` command belongs to the original frozen checkout.
  At a later results/documentation commit its guard deliberately refuses to train.
  The reviewer launcher and Colab handle the original checkout automatically.

The protocol-v1 tag remains on b6905b4746508ca81aa7764808d2f3205e120d51.
Source/configuration, fold membership, hyperparameter choices and numerical
evaluation results are preserved. Documentation updates do not amend methodology.
