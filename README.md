# Diabetes Risk Classification

Comparison of Categorical Naive Bayes and Multinomial Logistic Regression using a synthetic Kaggle dataset.

## Dataset

[Kaggle Dataset](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction)

- 15,000 records and 17 features.
- Three classes: Low, Moderate and High.
- Five primary features: Age, BMI, Family History, Fasting Blood Sugar and HbA1c.
- 12,000 development records; 3,000 excluded due to previous exploration.

## Methodology

- Categorical Naive Bayes: Quantile binning and categorical encoding.
- Multinomial Logistic Regression: Standardization and one-hot encoding.
- Stratified nested cross-validation: 5 outer folds and 3 inner folds.
- Hyperparameter selection using macro ROC-AUC.

## Results

| Model | Accuracy | ROC-AUC | Log Loss |
|---|---:|---:|---:|
| Naive Bayes | 77.88% | 0.9113 | 0.5055 |
| Logistic Regression | 79.41% | 0.9191 | 0.4573 |

Logistic Regression achieved slightly better performance.
The results are descriptive and do not establish clinical validity.

## Hyperparameter comparison

Each row averages three inner validation scores in each of five outer training sets. The selection rule favors preferred settings within 0.001 of the highest eligible macro OvR ROC-AUC in each round. The last column counts selections across rounds. Only held-out outer scores appear in the Results table above.

### Naive Bayes

| Settings | Mean validation AUC | Selected / 5 |
|---|---:|---:|
| alpha=10.0, n_bins=20 | 0.91155 | 5 |
| alpha=10.0, n_bins=30 | 0.91130 | 0 |
| alpha=1.0, n_bins=20 | 0.91129 | 0 |
| alpha=1.0, n_bins=30 | 0.91120 | 0 |
| alpha=0.1, n_bins=20 | 0.91118 | 0 |
| alpha=0.1, n_bins=30 | 0.91109 | 0 |
| alpha=100.0, n_bins=20 | 0.90952 | 0 |
| alpha=10.0, n_bins=10 | 0.90905 | 0 |
| alpha=100.0, n_bins=10 | 0.90899 | 0 |
| alpha=1.0, n_bins=10 | 0.90883 | 0 |
| alpha=0.1, n_bins=10 | 0.90879 | 0 |
| alpha=100.0, n_bins=30 | 0.90691 | 0 |
| alpha=100.0, n_bins=5 | 0.89961 | 0 |
| alpha=10.0, n_bins=5 | 0.89912 | 0 |
| alpha=1.0, n_bins=5 | 0.89896 | 0 |
| alpha=0.1, n_bins=5 | 0.89893 | 0 |

### Logistic regression

| Settings | Mean validation AUC | Selected / 5 |
|---|---:|---:|
| C=10.0, class_weight=None | 0.91905 | 0 |
| C=1.0, class_weight=None | 0.91904 | 0 |
| C=0.1, class_weight=None | 0.91899 | 5 |
| C=0.01, class_weight=None | 0.91758 | 0 |
| C=0.1, class_weight=balanced | 0.91284 | 0 |
| C=10.0, class_weight=balanced | 0.91283 | 0 |
| C=1.0, class_weight=balanced | 0.91283 | 0 |
| C=0.01, class_weight=balanced | 0.91270 | 0 |

Across all five rounds, Naive Bayes selected alpha=10 and 20 bins. Logistic regression selected C=0.1 without class weighting. Although C=10 averaged 0.91905 versus 0.91899 for C=0.1, the smaller C qualified within the tolerance in every round and was preferred for stronger regularization.

[Fold-level validation scores](Results/hyperparameter_comparison.csv)

## Testing and error analysis

[Evaluation notebook](Testing_and_Evaluation.ipynb) · [Class metrics](Results/metrics.csv) · [Outer scores](Results/folds.csv) · [Example predictions](Results/examples.csv)

Logistic regression made 9,529 correct predictions versus 9,345 for Naive Bayes. Its pooled macro F1 was 0.7441 versus 0.7374. For Moderate risk, Naive Bayes recovered 65.20% of cases versus 56.97% for logistic regression. Always predicting Low gives 60% accuracy.

![Confusion matrices with actual classes in rows](Results/errors.png)

Open the evaluation notebook in a fresh Colab session to check archived predictions and test saved models. Its saved outputs come from local runs. The seven examples have no reference labels. The validator warns about negative ages but still predicts. Prior exploration and feature selection informed by the synthetic generator limit generalization.

## Run the Project

[Open in Google Colab](https://colab.research.google.com/github/shadenimreizeiq/diabetes-risk-nb-lr/blob/master/Diabetes_NB_LR.ipynb)

Run the notebook cells in order and set START_FULL_TRAINING to True after verification.

## Project Files

- Diabetes_NB_LR.ipynb: Reproducible experiment.
- models.py: Original model pipeline definitions.
- results.csv: Experimental results.

The notebook uses the frozen protocol-v1 training source.

[Full archived methodology and results](https://github.com/shadenimreizeiq/diabetes-risk-nb-lr/tree/0762912ac9afa362472096e50351789412a2af10)
