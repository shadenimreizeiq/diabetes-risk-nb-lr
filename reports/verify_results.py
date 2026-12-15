"""Post-run integrity audit; never fits models or selects new settings."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from src.pipelines import select_candidate
from src.reproducibility import PROTOCOL, ROOT, read_json, verify, write_json


def main():
    config, development, manifest = verify()
    output = ROOT / "outputs" / "nested_v1"
    status = read_json(output / "status.json")
    assert status["status"] == "complete", status
    metrics = pd.read_csv(output / "outer_metrics.csv")
    assert len(metrics) == 30
    folds = read_json(PROTOCOL / "folds.json")["outer"]
    classes = config["class_order"]
    actual_target = development.set_index("patient_id")[config["target"]]
    checked_rows = 0
    for panel in ["main_5", "all_17"]:
        for name in config["pipeline_order"]:
            context = output / panel / name
            predictions = pd.read_csv(context / "out_of_fold_predictions.csv")
            assert predictions.patient_id.tolist() == development.patient_id.tolist()
            assert not predictions.patient_id.duplicated().any()
            assert predictions.actual.tolist() == actual_target.loc[predictions.patient_id].tolist()
            probability = predictions[[f"probability_{label}" for label in classes]].to_numpy()
            assert np.isfinite(probability).all()
            np.testing.assert_allclose(probability.sum(axis=1), 1)
            for fold in folds:
                mask = predictions.outer_fold == fold["fold"]
                assert np.flatnonzero(mask).tolist() == fold["validation_positions"]
                target = predictions.loc[mask, "actual"]
                values = probability[mask]
                saved = metrics.loc[(metrics.panel == panel) & (metrics.pipeline == name)
                                    & (metrics.outer_fold == fold["fold"])].iloc[0]
                np.testing.assert_allclose(saved.macro_ovr_auc,
                    roc_auc_score(target, values, labels=classes, multi_class="ovr", average="macro"), atol=1e-12)
                np.testing.assert_allclose(saved.log_loss, log_loss(target, values, labels=classes), atol=1e-12)
                predicted = np.asarray(classes)[values.argmax(axis=1)]
                np.testing.assert_allclose(saved.accuracy, accuracy_score(target, predicted), atol=1e-12)
            assert pd.read_csv(context / "confusion_matrix.csv", index_col=0).to_numpy().sum() == 12000
            checked_rows += len(predictions)
    searches = list(output.rglob("candidates.json"))
    assert len(searches) == 32
    inner_fits, convergence_notes, failed_fits, edge_warnings = 0, 0, 0, 0
    for path in searches:
        candidates = read_json(path)
        selection = read_json(path.parent / "selection.json")
        name = path.parent.parent.name if path.parent.name.startswith("fold_") else path.parent.name
        selected, recomputed = select_candidate(name, candidates, config["selection_tolerance"])
        assert recomputed["selected_candidate_id"] == selection["selected_candidate_id"]
        assert selection["refit"]["eligible"]
        assert -1e-12 <= selection["selection_gap"] <= 0.001 + 1e-12
        for candidate in candidates:
            assert len(candidate["folds"]) == 3
            for record in candidate["folds"]:
                inner_fits += 1
                if record["error"]:
                    failed_fits += 1
                for warning in record["warnings"]:
                    convergence_notes += warning["category"] == "ConvergenceWarning"
                    edge_warnings += "Bins whose width are too small" in warning["message"]
                if candidate["eligible"]:
                    assert record["eligible"] and record["auc"] is not None
    assert inner_fits == 1752
    models = ROOT / "models" / "protocol-v1"
    for name in ["naive_bayes", "logistic_regression"]:
        assert (models / f"{name}.joblib").exists()
        metadata = read_json(models / f"{name}_metadata.json")
        assert metadata["feature_names"] == config["main_features"]
        assert metadata["class_order"] == classes
        assert metadata["manifest"] == manifest
    summary = {
        "status": "passed", "frozen_commit": status["commit"],
        "outer_evaluations": len(metrics), "oof_records_checked": checked_rows,
        "searches": len(searches), "inner_fits_checked": inner_fits,
        "selected_refits_checked": len(searches), "failed_inner_fits": failed_fits,
        "inner_convergence_warnings": convergence_notes,
        "recorded_duplicate_edge_warnings": edge_warnings,
        "checks": ["Frozen input hashes/runtime match", "Original development order and membership",
                   "Every OOF record belongs to its saved outer validation fold",
                   "Recomputed per-fold AUC, accuracy and log loss match saved values",
                   "Probabilities finite and normalized; confusion totals correct",
                   "All tolerance-rule selections reproducible; both primary models and metadata saved"],
    }
    write_json(ROOT / "reports" / "verification.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
