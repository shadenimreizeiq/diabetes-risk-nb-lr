"""Frozen nested cross-validation with auditable candidate fits and primary refits."""

from datetime import datetime, timezone
import json
import traceback
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score, roc_curve

from .pipelines import build_pipeline, fitted_diagnostics, select_candidate
from .reproducibility import PROTOCOL, ROOT, read_json, require_freeze, verify, write_json

OUTPUT = ROOT / "outputs" / "nested_v1"
MODELS = ROOT / "models" / "protocol-v1"


def probabilities(pipeline, features, classes):
    result = pipeline.predict_proba(features)
    actual = pipeline.named_steps["model"].classes_.tolist()
    result = result[:, [actual.index(label) for label in classes]]
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1):
        raise ValueError("Invalid probability predictions")
    return result


def fit_checked(pipeline, features, target):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        error = None
        try:
            pipeline.fit(features, target)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
    notes = [{"category": note.category.__name__, "message": str(note.message)} for note in caught]
    converged = not any(issubclass(note.category, ConvergenceWarning) for note in caught)
    diagnostic = fitted_diagnostics(pipeline) if error is None else {}
    return pipeline, {"eligible": error is None and converged, "error": error, "warnings": notes,
                      "diagnostics": diagnostic, "class_counts": target.value_counts().to_dict()}


def evaluate_candidate(template, parameters, candidate_id, features, target, splits, classes):
    scores, diagnostics = [], []
    for inner_fold, split in enumerate(splits, 1):
        train = split["train_relative_positions"]
        validation = split["validation_relative_positions"]
        fitted, diagnostic = fit_checked(clone(template).set_params(**parameters), features.iloc[train], target.iloc[train])
        diagnostic["inner_fold"] = inner_fold
        score = None
        if diagnostic["eligible"]:
            try:
                prediction = probabilities(fitted, features.iloc[validation], classes)
                score = float(roc_auc_score(target.iloc[validation], prediction, labels=classes,
                                            multi_class="ovr", average="macro"))
                if not np.isfinite(score):
                    raise ValueError("Non-finite ROC-AUC")
            except Exception as exception:
                diagnostic["eligible"] = False
                diagnostic["error"] = f"Scoring failed: {type(exception).__name__}: {exception}"
                score = None
        diagnostic["auc"] = score
        diagnostics.append(diagnostic)
        scores.append(score)
    eligible = all(diagnostic["eligible"] for diagnostic in diagnostics)
    return {"candidate_id": candidate_id, "parameters": parameters, "eligible": eligible,
            "mean_auc": float(np.mean(scores)) if eligible else None, "folds": diagnostics}


def search(name, features, target, splits, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    template, grid = build_pipeline(name, features, config)
    candidates = joblib.Parallel(n_jobs=config["n_jobs"])(
        joblib.delayed(evaluate_candidate)(template, parameters, candidate_id, features, target,
                                          splits, config["class_order"])
        for candidate_id, parameters in enumerate(grid)
    )
    write_json(directory / "candidates.json", candidates)
    flat = []
    for candidate in candidates:
        flat.append({"candidate_id": candidate["candidate_id"], "eligible": candidate["eligible"],
                     "mean_auc": candidate["mean_auc"], **candidate["parameters"],
                     **{f"inner_{i}_auc": record["auc"] for i, record in enumerate(candidate["folds"], 1)}})
    pd.DataFrame(flat).to_csv(directory / "candidates.csv", index=False)
    with (directory / "warnings_errors.jsonl").open("w", encoding="utf-8") as stream:
        for candidate in candidates:
            for diagnostic in candidate["folds"]:
                if diagnostic["warnings"] or diagnostic["error"]:
                    stream.write(json.dumps({"context": str(directory.relative_to(ROOT)),
                                             "parameters": candidate["parameters"], **diagnostic}) + "\n")
    selected, selection = select_candidate(name, candidates, config["selection_tolerance"])
    fig, ax = plt.subplots(figsize=(8, 4))
    eligible_rows = [row for row in candidates if row["eligible"]]
    ax.plot([row["candidate_id"] for row in eligible_rows], [row["mean_auc"] for row in eligible_rows], "o-")
    ax.scatter([selected["candidate_id"]], [selected["mean_auc"]], color="red", marker="*", s=130, label="Tolerance-rule selection")
    ax.set(xlabel="Candidate ID (parameter mapping in candidates.csv)", ylabel="Inner-CV mean macro OvR ROC-AUC",
           title=f"{name}: selection scores, not outer performance estimates")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "hyperparameter_selection.png", dpi=140)
    plt.close(fig)
    fitted, diagnostic = fit_checked(clone(template).set_params(**selected["parameters"]), features, target)
    selection["refit"] = diagnostic
    write_json(directory / "selection.json", selection)
    if not diagnostic["eligible"]:
        raise RuntimeError(f"Selected refit failed or did not converge. See {directory / 'selection.json'}")
    return fitted, selection


def metrics(target, prediction, classes):
    labels = np.asarray(classes)[prediction.argmax(axis=1)]
    aucs = roc_auc_score(target, prediction, labels=classes, multi_class="ovr", average=None)
    return {
        "macro_ovr_auc": float(np.mean(aucs)),
        **{f"auc_{label}": float(value) for label, value in zip(classes, aucs)},
        "accuracy": float(accuracy_score(target, labels)),
        "log_loss": float(log_loss(target, prediction, labels=classes)),
    }, confusion_matrix(target, labels, labels=classes)


def save_roc(name, panel, target, prediction, classes, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for index, label in enumerate(classes):
        fpr, tpr, _ = roc_curve((target == label).astype(int), prediction[:, index])
        pooled_auc = roc_auc_score(target == label, prediction[:, index])
        ax.plot(fpr, tpr, label=f"{label}: pooled AUC {pooled_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02),
           title=f"{panel} / {name}\nIllustrative pooled out-of-fold ROC; five fitted models")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_confusion(matrix, classes, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    for (row, column), count in np.ndenumerate(matrix):
        ax.text(column, row, str(count), ha="center", va="center")
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes,
           xlabel="Predicted class", ylabel="Actual class", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def schema_for(features):
    schema = {}
    for column in features:
        values = features[column]
        if pd.api.types.is_numeric_dtype(values):
            schema[column] = {"type": "numeric", "minimum": float(values.min()), "maximum": float(values.max())}
        else:
            schema[column] = {"type": "categorical", "allowed": sorted(values.dropna().unique().tolist())}
    return schema


def report_results(rows, selections, config, manifest, commit):
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["panel", "pipeline"]).agg(
        mean_auc=("macro_ovr_auc", "mean"), sample_sd_auc=("macro_ovr_auc", "std"),
        mean_accuracy=("accuracy", "mean"), mean_log_loss=("log_loss", "mean"),
    ).reset_index()
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    differences = []
    for panel in frame["panel"].unique():
        wide = frame.loc[frame["panel"] == panel].pivot(index="outer_fold", columns="pipeline", values="macro_ovr_auc")
        for left, right in [("logistic_regression", "naive_bayes"), ("logistic_binned", "logistic_regression"),
                            ("logistic_binned", "naive_bayes")]:
            for fold, value in (wide[left] - wide[right]).items():
                differences.append({"panel": panel, "comparison": f"{left} minus {right}",
                                    "outer_fold": int(fold), "auc_difference": value})
    differences = pd.DataFrame(differences)
    differences.to_csv(OUTPUT / "paired_differences.csv", index=False)
    differences.groupby(["panel", "comparison"]).agg(
        mean=("auc_difference", "mean"), minimum=("auc_difference", "min"), maximum=("auc_difference", "max"),
        positive_folds=("auc_difference", lambda values: int((values > 0).sum())),
    ).to_csv(OUTPUT / "paired_summary.csv")
    pd.DataFrame(selections).to_csv(OUTPUT / "selected_hyperparameters.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{row.panel}\n{row.pipeline}" for row in summary.itertuples()]
    ax.bar(range(len(summary)), summary["mean_auc"], yerr=summary["sample_sd_auc"], capsize=4)
    ax.set_xticks(range(len(summary)), labels, rotation=20, ha="right", fontsize=8)
    ax.set(ylabel="Mean outer-fold macro OvR ROC-AUC", ylim=(0.5, 1),
           title="Nested 5 x 3 CV; error bars are descriptive fold SDs")
    fig.tight_layout()
    fig.savefig(OUTPUT / "nested_comparison.png", dpi=160)
    plt.close(fig)
    lines = ["NESTED EVALUATION REPORT — SYNTHETIC DIABETES RISK", "", f"Frozen commit: {commit}",
             f"Runtime versions: {json.dumps(manifest['versions'])}",
             "Development records: 12,000. Previously used 3,000 records excluded.",
             "Primary: main_5 / Naive Bayes versus continuous Logistic Regression.",
             "", "Mean outer-fold macro OvR AUC +/- sample SD; secondary metrics are not tuned:"]
    for row in summary.itertuples():
        lines.append(f"{row.panel} / {row.pipeline}: AUC {row.mean_auc:.4f} +/- {row.sample_sd_auc:.4f}; "
                     f"accuracy {row.mean_accuracy:.4f}; log loss {row.mean_log_loss:.4f}")
    baseline_table = frame.loc[frame.pipeline == "naive_bayes",
                               ["panel", "outer_fold", "baseline_accuracy", "baseline_log_loss"]]
    lines.extend(["", "Baselines (fold-specific):", baseline_table.to_string(index=False),
                  "", "Interpretation and limitations:",
                  "AUC describes ranking; it is not accuracy or probability calibration.",
                  "Fold SDs are descriptive, not confidence intervals; no significance or winner claim is made.",
                  "Feature panel informed by generator and earlier exploratory CV. Nested evaluation cannot erase that history.",
                  "Pipelines use different preprocessing. Binned LR is a secondary sensitivity analysis, not perfect isolation.",
                  "OvR AUC may vary with the mixture of rest classes. Multinomial LR ignores the ordinal target order.",
                  "Pooled ROC curves use five different models; per-fold AUC means are the headline results.",
                  "Balanced class weighting, when selected, affects interpretation of accuracy and log loss.",
                  "Grid-boundary selections are boundary-limited; grids are not extended after seeing results.",
                  "Final refitted models have no separate new performance estimate.",
                  "Academic demonstration on synthetic labels; no real-patient or clinical validity established.",
                  "", "Open external items:", *config["open_items"]])
    (ROOT / "reports" / "nested_evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    config, development, manifest = verify()
    commit = require_freeze()
    if OUTPUT.exists():
        raise RuntimeError(f"Run directory already exists: {OUTPUT}. No results overwritten; inspect status before proceeding.")
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT / "status.json", {"status": "running", "commit": commit,
               "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        all_features = development.drop(columns=[config["id_column"], config["target"]])
        target = development[config["target"]]
        classes = config["class_order"]
        folds = read_json(PROTOCOL / "folds.json")
        panels = {"main_5": config["main_features"], "all_17": all_features.columns.tolist()}
        all_features.isna().sum().rename("missing_count").to_csv(OUTPUT / "development_missingness.csv")
        rows, selections = [], []
        for panel, columns in panels.items():
            features = all_features[columns]
            for name in config["pipeline_order"]:
                context = OUTPUT / panel / name
                context.mkdir(parents=True)
                oof = np.full((len(features), len(classes)), np.nan)
                fold_numbers = np.zeros(len(features), dtype=int)
                total_confusion = np.zeros((len(classes), len(classes)), dtype=int)
                for fold in folds["outer"]:
                    number = fold["fold"]
                    train, validation = fold["train_positions"], fold["validation_positions"]
                    print(f"{panel} / {name} / outer {number}/{config['outer_folds']}: inner search", flush=True)
                    fitted, selection = search(name, features.iloc[train], target.iloc[train],
                                               fold["inner_splits"], config, context / f"fold_{number}")
                    prediction = probabilities(fitted, features.iloc[validation], classes)
                    score, matrix = metrics(target.iloc[validation], prediction, classes)
                    prior = target.iloc[train].value_counts(normalize=True).reindex(classes).to_numpy()
                    baseline = np.tile(prior, (len(validation), 1))
                    majority = classes[int(prior.argmax())]
                    rows.append({"panel": panel, "pipeline": name, "outer_fold": number, **score,
                                 "baseline_accuracy": float(np.mean(target.iloc[validation] == majority)),
                                 "baseline_log_loss": float(log_loss(target.iloc[validation], baseline, labels=classes))})
                    selections.append({"panel": panel, "pipeline": name, "outer_fold": number,
                                       **{key: json.dumps(value) if isinstance(value, dict) else value
                                          for key, value in selection.items()}})
                    oof[validation] = prediction
                    fold_numbers[validation] = number
                    total_confusion += matrix
                    pd.DataFrame(rows).to_csv(OUTPUT / "outer_metrics.csv", index=False)
                    print(f"  AUC={score['macro_ovr_auc']:.5f}; selected={selection['selected_parameters']}", flush=True)
                if not np.isfinite(oof).all() or (fold_numbers == 0).any():
                    raise RuntimeError("Incomplete out-of-fold predictions")
                oof_frame = pd.DataFrame({config["id_column"]: development[config["id_column"]],
                                          "actual": target, "predicted": np.asarray(classes)[oof.argmax(axis=1)],
                                          "outer_fold": fold_numbers,
                                          **{f"probability_{label}": oof[:, i] for i, label in enumerate(classes)}})
                oof_frame.to_csv(context / "out_of_fold_predictions.csv", index=False)
                pd.DataFrame(total_confusion, index=classes, columns=classes).to_csv(context / "confusion_matrix.csv")
                save_roc(name, panel, target, oof, classes, context / "roc.png")
                save_confusion(total_confusion, classes, f"{panel} / {name}", context / "confusion_matrix.png")
        for name in ["naive_bayes", "logistic_regression"]:
            print(f"Final development selection and refit: {name}", flush=True)
            features = all_features[config["main_features"]]
            fitted, selection = search(name, features, target, folds["final_inner"], config,
                                       OUTPUT / "final_selection" / name)
            MODELS.mkdir(parents=True, exist_ok=True)
            joblib.dump(fitted, MODELS / f"{name}.joblib")
            write_json(MODELS / f"{name}_metadata.json", {
                "protocol": config["version"], "frozen_commit": commit,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "manifest": manifest, "feature_names": config["main_features"],
                "schema": schema_for(features), "class_order": fitted.named_steps["model"].classes_.tolist(),
                "selection": selection,
                "label": "Academic demonstration trained on synthetic data. Labels are simulated. Not validated and not for health decisions.",
            })
        report_results(rows, selections, config, manifest, commit)
        write_json(OUTPUT / "status.json", {"status": "complete", "commit": commit,
                   "finished_utc": datetime.now(timezone.utc).isoformat()})
        print(f"Completed all six experiments and two final primary refits. Report: {ROOT / 'reports' / 'nested_evaluation.txt'}", flush=True)
    except Exception as error:
        write_json(OUTPUT / "status.json", {"status": "failed", "commit": commit,
                   "error": str(error), "traceback": traceback.format_exc()})
        raise
