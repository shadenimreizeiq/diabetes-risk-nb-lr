import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import DATA_PATH, LABELS, TARGET


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Place diabetes_risk.csv at {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH)
    if TARGET not in frame or "patient_id" not in frame:
        raise ValueError("Expected diabetes_risk and patient_id columns")
    if frame[TARGET].isna().any() or set(frame[TARGET].unique()) != set(LABELS):
        raise ValueError("Target must contain Low, Moderate and High without missing labels")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValueError("Patient IDs must be present and unique before splitting")
    return frame


def make_preprocessor(features):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])


def inspect_data():
    frame = load_data()
    print(f"Dataset: {DATA_PATH}\nRows: {len(frame):,}")
    print(f"Input features: {len(frame.columns) - 2} (patient_id excluded)")
    print("\nTarget distribution:")
    print(frame[TARGET].value_counts().reindex(LABELS).to_string())
    print("\nMissing values:")
    missing = frame.isna().sum()
    print(missing[missing > 0].to_string())
    print("\nSynthetic data: results describe generated labels, not clinical validity.")
    print("Next: --prepare, verify/test, commit and tag protocol-v1, then --train for frozen nested CV.")
