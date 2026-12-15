"""Training-only feature analysis: python -m src.analyze_features.

The five candidate panels are exploratory and informed by the supplied generator.
Cross-validation scores guide selection; they are not final test performance.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler,
)

from .config import OUTPUT_DIR, RANDOM_STATE, TARGET
from .data import load_data


def reserve_unknown_category(values):
    # Known categories start at one; zero is reserved for unseen categories.
    return values + 1


def make_candidate(model, features):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    if model == "naive_bayes":
        number_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("bins", KBinsDiscretizer(
                n_bins=10, encode="ordinal", strategy="quantile", subsample=None,
                quantile_method="averaged_inverted_cdf",
            )),
        ])
        category_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("reserve_unknown", FunctionTransformer(reserve_unknown_category)),
        ])
        classifier = CategoricalNB()
        grid = {"model__alpha": [0.1, 1.0, 10.0],
                "preprocess__numeric__bins__n_bins": [5, 10, 20]}
    else:
        number_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        category_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        classifier = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0],
                "model__class_weight": [None, "balanced"]}
    preprocessing = ColumnTransformer([
        ("numeric", number_pipeline, numeric),
        ("categorical", category_pipeline, categorical),
    ])
    return Pipeline([("preprocess", preprocessing), ("model", classifier)]), grid


def main():
    output = OUTPUT_DIR / "feature_analysis"
    output.mkdir(parents=True, exist_ok=True)
    frame = load_data()
    assignments = pd.read_csv(OUTPUT_DIR / "quick" / "split_assignments.csv")
    if assignments["patient_id"].duplicated().any() or set(assignments["patient_id"]) != set(frame["patient_id"]):
        raise ValueError("Saved split assignments do not match the dataset")
    train_ids = assignments.loc[assignments["split"] == "train", "patient_id"]
    training = frame.loc[frame["patient_id"].isin(train_ids)].copy()
    features = training.drop(columns=[TARGET, "patient_id"])
    target = training[TARGET]
    print(f"Analyzing {len(training)} training records; held-out test records excluded.", flush=True)

    encoded = features.copy()
    discrete = []
    for column in features:
        is_category = not pd.api.types.is_numeric_dtype(features[column])
        discrete.append(is_category)
        encoded[column] = (
            pd.factorize(features[column].fillna("Missing"))[0]
            if is_category else features[column].fillna(features[column].median())
        )
    mi = mutual_info_classif(encoded, target, discrete_features=discrete, random_state=RANDOM_STATE)
    ranking = pd.DataFrame({"feature": features.columns, "mutual_information": mi})
    ranking = ranking.sort_values("mutual_information", ascending=False)
    ranking.to_csv(output / "feature_signal.csv", index=False)
    quality = pd.DataFrame({
        "feature": features.columns,
        "dtype": features.dtypes.astype(str).values,
        "missing_count": features.isna().sum().values,
        "missing_percent": features.isna().mean().values * 100,
        "unique_values": features.nunique().values,
    })
    quality.to_csv(output / "data_quality.csv", index=False)
    correlations = features.select_dtypes(include="number").corr(method="spearman")
    correlations.to_csv(output / "numeric_spearman.csv")
    features.select_dtypes(include="number").join(target).groupby(TARGET).median().to_csv(
        output / "numeric_class_medians.csv"
    )
    correlated_pairs = [
        {"feature_1": left, "feature_2": right, "spearman": correlations.loc[left, right]}
        for i, left in enumerate(correlations.columns)
        for right in correlations.columns[i + 1:]
        if abs(correlations.loc[left, right]) >= 0.8
    ]
    core = ["age", "bmi", "family_history_diabetes", "fasting_blood_sugar", "hba1c_level"]
    # Five variables directly enter the supplied synthetic label generator.
    # Keep panel names explicit; no feature ranking uses the held-out test data.
    panels = {
        "all_17": features.columns.tolist(),
        "generator_core_5": core,
        "core_without_fasting_4": [c for c in core if c != "fasting_blood_sugar"],
        "core_without_hba1c_4": [c for c in core if c != "hba1c_level"],
        "non_lab_4": ["age", "bmi", "family_history_diabetes", "physical_activity_level"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    for panel, columns in panels.items():
        for model in ["naive_bayes", "logistic_regression"]:
            print(f"5-fold ROC-AUC search: {panel} / {model}", flush=True)
            pipeline, grid = make_candidate(model, features[columns])
            search = GridSearchCV(
                pipeline, grid, scoring="roc_auc_ovr", cv=cv, refit=False,
                n_jobs=2, error_score="raise", return_train_score=True,
            )
            search.fit(features[columns], target)
            pd.DataFrame(search.cv_results_).to_csv(output / f"{panel}_{model}_cv.csv", index=False)
            best = search.best_index_
            results.append({
                "panel": panel, "model": model, "n_features": len(columns),
                "mean_cv_roc_auc_ovr_macro": search.best_score_,
                "std_cv_roc_auc": search.cv_results_["std_test_score"][best],
                "best_parameters": json.dumps(search.best_params_),
            })
            pd.DataFrame(results).to_csv(output / "panel_comparison.csv", index=False)
    scores = pd.DataFrame(results)
    plt.figure(figsize=(9, 6))
    ordered = ranking.sort_values("mutual_information")
    plt.barh(ordered["feature"], ordered["mutual_information"], color="#277DA8")
    plt.xlabel("Mutual information with synthetic risk label (training data only)")
    plt.title("Individual feature signal: association does not establish necessity")
    plt.tight_layout()
    plt.savefig(output / "feature_signal.png", dpi=160)
    plt.close()
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, model in [(-0.18, "naive_bayes"), (0.18, "logistic_regression")]:
        subset = scores.loc[scores["model"] == model].set_index("panel").loc[list(panels)]
        ax.bar(np.arange(len(panels)) + offset, subset["mean_cv_roc_auc_ovr_macro"],
               width=0.36, yerr=subset["std_cv_roc_auc"], capsize=3, label=model)
    ax.set_xticks(np.arange(len(panels)), list(panels), rotation=15, ha="right")
    ax.set_ylabel("5-fold macro OvR ROC-AUC (training data)")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "panel_comparison.png", dpi=160)
    plt.close(fig)
    details = {
        "training_rows": len(training), "held_out_rows_excluded": len(frame) - len(training),
        "training_class_counts": target.value_counts().to_dict(),
        "duplicate_training_records_excluding_id": int(training.drop(columns="patient_id").duplicated().sum()),
        "constant_features": features.columns[features.nunique() <= 1].tolist(),
        "strong_numeric_correlations_abs_ge_0_8": correlated_pairs,
        "panels": panels,
        "metric": "macro-average one-vs-rest ROC-AUC using predict_proba; sklearn roc_auc_ovr",
        "cv_folds": 5, "random_state": RANDOM_STATE,
        "naive_bayes_variant": "CategoricalNB with training-fold quantile bins for numeric predictors",
        "limits": [
            "Synthetic data; candidate core informed by the supplied generator, not discovered blindly.",
            "Panel and hyperparameter selection use the same CV: scores are exploratory and optimistically selected.",
            "No final test evaluation or final deployment model is produced by this analysis.",
            "Original test split was evaluated previously for the earlier tree-model experiment.",
            "These scores do not establish real-world medical accuracy or a statistically significant winner.",
        ],
    }
    (output / "analysis.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(scores.to_string(index=False))
    print(f"Analysis saved to {output}", flush=True)


if __name__ == "__main__":
    main()
