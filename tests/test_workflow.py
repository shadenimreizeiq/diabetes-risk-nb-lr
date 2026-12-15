import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.evaluation import fit_checked, metrics, probabilities, schema_for
from src.pipelines import build_pipeline, select_candidate
from src.predict import validate_record
from src.reproducibility import PROTOCOL, development_data, fold_manifest, read_json


def toy_data():
    rng = np.random.default_rng(7)
    target = pd.Series(np.tile(["High", "Low", "Moderate"], 30))
    features = pd.DataFrame({
        "age": rng.uniform(20, 70, len(target)),
        "bmi": rng.normal(26, 3, len(target)),
        "family_history_diabetes": np.tile(["Yes", "No", "Yes"], 30),
        "fasting_blood_sugar": rng.uniform(80, 220, len(target)),
        "hba1c_level": rng.uniform(4, 9, len(target)),
    })
    return features, target


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(PROTOCOL / "config.json")

    def test_selection_prefers_fewer_bins_then_smoothing_inside_tolerance(self):
        candidates = [
            {"candidate_id": 0, "eligible": True, "mean_auc": 0.9200,
             "parameters": {"model__alpha": 1, "preprocess__numeric__bins__n_bins": 20}},
            {"candidate_id": 1, "eligible": True, "mean_auc": 0.9195,
             "parameters": {"model__alpha": 100, "preprocess__numeric__bins__n_bins": 5}},
            {"candidate_id": 2, "eligible": True, "mean_auc": 0.9180,
             "parameters": {"model__alpha": 100, "preprocess__numeric__bins__n_bins": 2}},
        ]
        selected, diagnostic = select_candidate("naive_bayes", candidates, 0.001)
        self.assertEqual(selected["candidate_id"], 1)
        self.assertEqual(diagnostic["tolerance_count"], 2)
        self.assertAlmostEqual(diagnostic["selection_gap"], 0.0005)

    def test_failed_candidate_cannot_win(self):
        candidates = [{"candidate_id": 0, "eligible": False, "mean_auc": None,
                       "parameters": {"model__C": 0.01, "model__class_weight": None}}]
        with self.assertRaises(RuntimeError):
            select_candidate("logistic_regression", candidates, 0.001)

    def test_lr_selection_prefers_small_c_then_no_weight(self):
        candidates = [
            {"candidate_id": i, "eligible": True, "mean_auc": 0.9,
             "parameters": {"model__C": c, "model__class_weight": weight}}
            for i, (c, weight) in enumerate([(1, None), (0.1, "balanced"), (0.1, None)])
        ]
        selected, _ = select_candidate("logistic_regression", candidates, 0.001)
        self.assertEqual(selected["candidate_id"], 2)

    def test_all_pipeline_grids_and_probabilities(self):
        features, target = toy_data()
        for name, expected_count in [("naive_bayes", 16), ("logistic_regression", 8), ("logistic_binned", 32)]:
            with self.subTest(name=name):
                pipeline, grid = build_pipeline(name, features, self.config)
                self.assertEqual(len(grid), expected_count)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    pipeline.set_params(**grid[0]).fit(features, target)
                result = probabilities(pipeline, features, self.config["class_order"])
                self.assertEqual(result.shape, (90, 3))
                np.testing.assert_allclose(result.sum(axis=1), 1)
                score, matrix = metrics(target, result, self.config["class_order"])
                self.assertTrue(np.isfinite(score["macro_ovr_auc"]))
                self.assertEqual(matrix.sum(), 90)

    def test_nb_unknown_and_missing_values_do_not_crash(self):
        features, target = toy_data()
        pipeline, grid = build_pipeline("naive_bayes", features, self.config)
        pipeline.set_params(**grid[0]).fit(features, target)
        future = features.iloc[:1].copy()
        future.loc[future.index[0], "family_history_diabetes"] = "Unsupported"
        future.loc[future.index[0], "bmi"] = np.nan
        result = pipeline.predict_proba(future)
        self.assertTrue(np.isfinite(result).all())
        metadata = {"feature_names": features.columns.tolist(), "schema": schema_for(features)}
        with self.assertRaises(ValueError):
            validate_record(future.iloc[0].to_dict(), metadata)

    def test_scaler_is_fitted_only_on_training_inputs(self):
        features, target = toy_data()
        pipeline, _ = build_pipeline("logistic_regression", features, self.config)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            pipeline.fit(features.iloc[:60], target.iloc[:60])
        scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
        self.assertEqual(scaler.n_samples_seen_, 60)
        np.testing.assert_allclose(scaler.mean_, features.iloc[:60].select_dtypes("number").mean())

    def test_serialization_round_trip(self):
        features, target = toy_data()
        pipeline, grid = build_pipeline("naive_bayes", features, self.config)
        pipeline.set_params(**grid[0]).fit(features, target)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(pipeline, path)
            restored = joblib.load(path)
            np.testing.assert_allclose(pipeline.predict_proba(features), restored.predict_proba(features))

    def test_convergence_warning_makes_fit_ineligible(self):
        features, target = toy_data()
        pipeline, _ = build_pipeline("logistic_regression", features, self.config)
        def warn_instead_of_fit(*args, **kwargs):
            warnings.warn("test convergence", ConvergenceWarning)
        with patch.object(pipeline, "fit", side_effect=warn_instead_of_fit), \
                patch("src.evaluation.fitted_diagnostics", return_value={}):
            _, diagnostic = fit_checked(pipeline, features, target)
        self.assertFalse(diagnostic["eligible"])
        self.assertEqual(diagnostic["warnings"][0]["category"], "ConvergenceWarning")

    def test_inference_validation_and_range_warning(self):
        features, _ = toy_data()
        metadata = {"feature_names": features.columns.tolist(), "schema": schema_for(features)}
        record = features.iloc[0].to_dict()
        record["age"] = 200
        _, notices = validate_record(record, metadata)
        self.assertEqual(len(notices), 1)
        for invalid in [float("nan"), float("inf"), True, "45"]:
            record["age"] = invalid
            with self.assertRaises(ValueError):
                validate_record(record, metadata)

    def test_development_split_preserves_original_order_and_excludes_test(self):
        development = development_data(self.config)
        original = pd.read_csv(PROTOCOL.parent / self.config["dataset"])
        assignments = pd.read_csv(PROTOCOL.parent / self.config["split_assignments"])
        train = set(assignments.loc[assignments.split == "train", "patient_id"])
        excluded = set(assignments.loc[assignments.split == "test", "patient_id"])
        expected = original.loc[original.patient_id.isin(train), "patient_id"].tolist()
        self.assertEqual(development.patient_id.tolist(), expected)
        self.assertEqual(len(development), 12000)
        self.assertFalse(set(expected) & excluded)

    def test_toy_end_to_end_outputs_and_saved_inference(self):
        from src.evaluation import run
        from src.predict import predict_record
        features, target = toy_data()
        development = features.assign(patient_id=np.arange(len(target)), diabetes_risk=target)
        config = dict(self.config, outer_folds=2, inner_folds=2, alpha=[1.0], bins=[5],
                      C=[1.0], class_weight=[None], n_jobs=1)
        folds = fold_manifest(development, config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reports").mkdir()
            with patch("src.evaluation.ROOT", root), \
                    patch("src.evaluation.OUTPUT", root / "outputs"), \
                    patch("src.evaluation.MODELS", root / "models"), \
                    patch("src.evaluation.verify", return_value=(config, development, {"versions": {}})), \
                    patch("src.evaluation.require_freeze", return_value="toy-test-only"), \
                    patch("src.evaluation.read_json", return_value=folds):
                run()
                self.assertEqual(json.loads((root / "outputs" / "status.json").read_text())["status"], "complete")
                for name in config["pipeline_order"]:
                    oof = pd.read_csv(root / "outputs" / "main_5" / name / "out_of_fold_predictions.csv")
                    self.assertEqual(len(oof), len(development))
                    self.assertFalse(oof.patient_id.duplicated().any())
                self.assertTrue((root / "outputs" / "final_selection" / "naive_bayes" / "hyperparameter_selection.png").exists())
                result = predict_record(features.iloc[0].to_dict(), "naive_bayes", root / "models")
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
                with self.assertRaises(RuntimeError):
                    run()


if __name__ == "__main__":
    unittest.main()
