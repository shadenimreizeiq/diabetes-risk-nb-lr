"""Importable estimators and transformations shared by evaluation and inference."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler,
)


def reserve_unknown_category(values):
    return values + 1


def build_pipeline(name, features, config):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if name in ("naive_bayes", "logistic_binned"):
        numeric_steps.append(("bins", KBinsDiscretizer(
            encode="ordinal", strategy="quantile", subsample=config["binning_subsample"],
            quantile_method=config["quantile_method"],
        )))
        if name == "logistic_binned":
            numeric_steps.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
    else:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [("impute", SimpleImputer(strategy="most_frequent"))]
    if name == "naive_bayes":
        categorical_steps.extend([
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("reserve_unknown", FunctionTransformer(reserve_unknown_category)),
        ])
        estimator = CategoricalNB()
        grid = {"model__alpha": config["alpha"], "preprocess__numeric__bins__n_bins": config["bins"]}
    else:
        categorical_steps.append(("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
        estimator = LogisticRegression(
            solver=config["solver"], penalty=config["penalty"],
            max_iter=config["max_iter"], random_state=config["inner_seed"],
        )
        grid = {"model__C": config["C"], "model__class_weight": config["class_weight"]}
        if name == "logistic_binned":
            grid["preprocess__numeric__bins__n_bins"] = config["bins"]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline(categorical_steps), categorical),
    ])
    pipeline = Pipeline([("preprocess", preprocessing), ("model", estimator)])
    return pipeline, list(ParameterGrid(grid))


def preference_key(name, parameters):
    bins = parameters.get("preprocess__numeric__bins__n_bins", 0)
    if name == "naive_bayes":
        return bins, -parameters["model__alpha"]
    base = (parameters["model__C"], parameters["model__class_weight"] is not None)
    return (bins, *base) if name == "logistic_binned" else base


def select_candidate(name, candidates, tolerance):
    eligible = [row for row in candidates if row["eligible"] and np.isfinite(row["mean_auc"])]
    if not eligible:
        raise RuntimeError("No candidate completed all inner folds with finite scores and no convergence warnings")
    maximum = max(row["mean_auc"] for row in eligible)
    close = [row for row in eligible if maximum - row["mean_auc"] <= tolerance]
    selected = min(close, key=lambda row: (*preference_key(name, row["parameters"]), row["candidate_id"]))
    return selected, {
        "maximum_inner_auc": maximum,
        "selected_inner_auc": selected["mean_auc"],
        "selection_gap": maximum - selected["mean_auc"],
        "tolerance_count": len(close),
        "eligible_count": len(eligible),
        "selected_candidate_id": selected["candidate_id"],
        "selected_parameters": selected["parameters"],
    }


def fitted_diagnostics(pipeline):
    preprocess = pipeline.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["numeric"]
    columns = next(columns for name, _, columns in preprocess.transformers_ if name == "numeric")
    bins = numeric.named_steps.get("bins")
    estimator = pipeline.named_steps["model"]
    return {
        "effective_bins": dict(zip(columns, map(int, bins.n_bins_))) if bins is not None else {},
        "iterations": np.asarray(getattr(estimator, "n_iter_", [])).tolist(),
    }
