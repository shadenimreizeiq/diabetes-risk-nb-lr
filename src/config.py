from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "diabetes_risk.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
TARGET = "diabetes_risk"
LABELS = ["Low", "Moderate", "High"]
RANDOM_STATE = 42
TEST_SIZE = 0.2

PARAM_GRIDS = {
    "random_forest": {
        "model__n_estimators": [100, 300],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1, 5],
    },
    "gradient_boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [2, 3],
    },
}

QUICK_GRIDS = {
    "random_forest": {
        "model__n_estimators": [100],
        "model__max_depth": [5, 10],
        "model__min_samples_leaf": [5],
    },
    "gradient_boosting": {
        "model__n_estimators": [100],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [2],
    },
}
