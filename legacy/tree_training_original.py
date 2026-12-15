import json
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
    classification_report, f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .config import (
    LABELS, MODEL_DIR, OUTPUT_DIR, PARAM_GRIDS, QUICK_GRIDS,
    RANDOM_STATE, TARGET, TEST_SIZE,
)
from .data import load_data, make_preprocessor


def compare_models(quick=False):
    frame = load_data()
    features = frame.drop(columns=[TARGET, "patient_id"])
    target = frame[TARGET]
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=TEST_SIZE,
        stratify=target, random_state=RANDOM_STATE,
    )
    mode = "quick" if quick else "full"
    output_dir = OUTPUT_DIR / mode
    model_dir = MODEL_DIR / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "patient_id": frame["patient_id"],
        "split": ["train" if i in train_x.index else "test" for i in frame.index],
    }).to_csv(output_dir / "split_assignments.csv", index=False)
    folds = 3 if quick else 5
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    grids = QUICK_GRIDS if quick else PARAM_GRIDS
    estimators = {
        "random_forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    results = []
    baseline = DummyClassifier(strategy="most_frequent").fit(train_x, train_y)
    baseline_predictions = baseline.predict(test_x)
    results.append({
        "model": "majority_baseline",
        "test_accuracy": accuracy_score(test_y, baseline_predictions),
        "test_macro_f1": f1_score(test_y, baseline_predictions, average="macro"),
        "test_balanced_accuracy": balanced_accuracy_score(test_y, baseline_predictions),
    })

    for name, estimator in estimators.items():
        print(f"Tuning {name}: {folds}-fold CV, mode={mode}", flush=True)
        pipeline = Pipeline([
            ("preprocessing", make_preprocessor(train_x)),
            ("model", estimator),
        ])
        search = GridSearchCV(
            pipeline, grids[name], scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
            refit="macro_f1", cv=cv, n_jobs=2, return_train_score=True,
            error_score="raise",
        )
        start = perf_counter()
        search.fit(train_x, train_y)
        seconds = perf_counter() - start
        predictions = search.predict(test_x)
        pd.DataFrame(search.cv_results_).to_csv(output_dir / f"{name}_cv.csv", index=False)
        report = classification_report(
            test_y, predictions, labels=LABELS, output_dict=True, zero_division=0,
        )
        (output_dir / f"{name}_report.json").write_text(json.dumps({
            "best_parameters": search.best_params_,
            "classification_report": report,
        }, indent=2), encoding="utf-8")
        pd.DataFrame({
            "patient_id": frame.loc[test_x.index, "patient_id"],
            "actual": test_y, "predicted": predictions,
        }).to_csv(output_dir / f"{name}_predictions.csv", index=False)
        ConfusionMatrixDisplay.from_predictions(test_y, predictions, labels=LABELS)
        plt.title(name.replace("_", " ").title())
        plt.tight_layout()
        plt.savefig(output_dir / f"{name}_confusion_matrix.png", dpi=150)
        plt.close()
        joblib.dump(search.best_estimator_, model_dir / f"{name}.joblib")
        results.append({
            "model": name, "cv_macro_f1": search.best_score_,
            "cv_macro_f1_std": search.cv_results_["std_test_macro_f1"][search.best_index_],
            "test_macro_f1": f1_score(test_y, predictions, average="macro"),
            "test_accuracy": accuracy_score(test_y, predictions),
            "test_balanced_accuracy": balanced_accuracy_score(test_y, predictions),
            "tuning_seconds": seconds,
        })

    comparison = pd.DataFrame(results)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    candidates = comparison.dropna(subset=["cv_macro_f1"])
    selected = candidates.loc[candidates["cv_macro_f1"].idxmax(), "model"]
    (output_dir / "run.json").write_text(json.dumps({
        "mode": mode, "random_state": RANDOM_STATE, "cv_folds": folds,
        "train_rows": len(train_x), "test_rows": len(test_x),
        "selected_by_training_cv": selected,
        "versions": {package: __import__(package).__version__
                     for package in ["pandas", "sklearn", "matplotlib", "joblib"]},
    }, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"\nSelected by training CV: {selected}\nResults: {output_dir}")
