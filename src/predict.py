"""Load locally created pipelines and validate the five-feature input contract."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .reproducibility import ROOT, read_json


def validate_record(record, metadata):
    if not isinstance(record, dict):
        raise ValueError("Input must be a JSON object")
    missing = set(metadata["feature_names"]) - set(record)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    if set(record) - set(metadata["feature_names"]):
        raise ValueError("Unexpected input fields; use the five fields listed in the model schema")
    notices, normalized = [], {}
    for name in metadata["feature_names"]:
        value, specification = record[name], metadata["schema"][name]
        if specification["type"] == "numeric":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite numeric value")
            normalized[name] = value
            if not specification["minimum"] <= value <= specification["maximum"]:
                notices.append(f"{name} is outside the observed training range "
                               f"[{specification['minimum']}, {specification['maximum']}]")
        else:
            if value not in specification["allowed"]:
                raise ValueError(f"{name} must be one of {specification['allowed']}")
            normalized[name] = value
    return pd.DataFrame([normalized], columns=metadata["feature_names"]), notices


def predict_record(record, model_name, model_directory=None):
    if model_name not in {"naive_bayes", "logistic_regression"}:
        raise ValueError("Unsupported model name")
    directory = Path(model_directory) if model_directory else ROOT / "models" / "protocol-v1"
    metadata = read_json(directory / f"{model_name}_metadata.json")
    features, notices = validate_record(record, metadata)
    fitted = joblib.load(directory / f"{model_name}.joblib")
    prediction = fitted.predict_proba(features)[0]
    classes = fitted.named_steps["model"].classes_.tolist()
    if classes != metadata["class_order"]:
        raise ValueError("Saved model and metadata class orders differ")
    return {"model": model_name, "label": metadata["label"], "warnings": notices,
            "predicted_category": classes[int(prediction.argmax())],
            "probabilities": dict(zip(classes, map(float, prediction)))}
