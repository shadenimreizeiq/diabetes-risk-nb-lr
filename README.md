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

## Run the Project

[Open in Google Colab](https://colab.research.google.com/github/shadenimreizeiq/diabetes-risk-nb-lr/blob/master/Diabetes_NB_LR.ipynb)

Run the notebook cells in order and set START_FULL_TRAINING to True after verification.

## Project Files

- Diabetes_NB_LR.ipynb: Reproducible experiment.
- models.py: Original model pipeline definitions.
- results.csv: Experimental results.

The notebook uses the frozen protocol-v1 training source.

[Full archived methodology and results](https://github.com/shadenimreizeiq/diabetes-risk-nb-lr/tree/0762912ac9afa362472096e50351789412a2af10)
