# Colab notebook

Private notebook created under the student's signed-in Google account:
https://colab.research.google.com/drive/1jc6gHJ2R7dhRFJxkb7iaYJYxqh-StITx

Runtime verified: Python 3.13.14, scikit-learn 1.9.1, numpy 2.5.5,
pandas 2.3.3, scipy 1.18.1, joblib 1.6.0, matplotlib 3.11.2.
Frozen training commit: b6905b4746508ca81aa7764808d2f3205e120d51.
The 11 workflow tests passed on Colab after the environment fixes below.

Colab-specific fixes in the notebook wrapper (training source unchanged):
- Create reports/ after cloning; Git does not preserve an empty directory.
- Stream child-process stdout/stderr into cell output so progress is visible.
- Set MPLBACKEND=Agg for child processes. Colab's inherited inline backend is not
  installed in the separate pinned environment and otherwise prevents importing matplotlib.
- Download the original Kaggle version-1 CSV directly with kagglehub, with exact
  SHA-256 verification before use. Local upload remains an alternative in the template.

Dataset version-1 source download SHA-256 matched the original local CSV:
486045ab6920ab071e1f3588c790b3d49c5c8d1abeebf341fea4177050389210.
No split membership/order, features, hyperparameters or evaluation choice changed.
Notebook sharing permissions were not changed. No university submission or Git push
was performed during cloud verification. Full cloud completion and the later
archive-download blocker are recorded in colab_verification.json. Subsequent GitHub
publication was separately requested by the student; it does not submit the assignment.
