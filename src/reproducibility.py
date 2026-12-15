"""Build and verify the immutable data/configuration manifest before evaluation."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions():
    return {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ["scikit-learn", "numpy", "pandas", "scipy", "joblib", "matplotlib"]
    }}


def development_data(config):
    frame = pd.read_csv(ROOT / config["dataset"])
    splits = pd.read_csv(ROOT / config["split_assignments"])
    identifier = config["id_column"]
    if len(frame) != config["expected_rows"] or frame[identifier].isna().any() or frame[identifier].duplicated().any():
        raise ValueError("Original dataset row count or patient IDs are invalid")
    if splits[identifier].isna().any() or splits[identifier].duplicated().any():
        raise ValueError("Split assignments contain invalid patient IDs")
    if set(splits[identifier]) != set(frame[identifier]) or set(splits["split"]) != {"train", "test"}:
        raise ValueError("Saved split assignments do not match the original dataset")
    counts = splits["split"].value_counts()
    if counts["train"] != config["development_rows"] or counts["test"] != config["excluded_rows"]:
        raise ValueError("Saved development/excluded split sizes changed")
    train_ids = splits.loc[splits["split"] == "train", identifier]
    development = frame.loc[frame[identifier].isin(train_ids)].copy().reset_index(drop=True)
    target = development[config["target"]]
    if target.isna().any() or sorted(target.unique()) != config["class_order"]:
        raise ValueError("Development target classes do not match the frozen class order")
    if development.drop(columns=[identifier, config["target"]]).shape[1] != 17:
        raise ValueError("Expected exactly 17 original predictors")
    return development


def fold_manifest(development, config):
    y = development[config["target"]]
    cv = StratifiedKFold(config["outer_folds"], shuffle=True, random_state=config["outer_seed"])
    folds = []
    for fold, (train, validation) in enumerate(cv.split(development, y), 1):
        inner = StratifiedKFold(config["inner_folds"], shuffle=True, random_state=config["inner_seed"])
        folds.append({
            "fold": fold, "train_positions": train.tolist(), "validation_positions": validation.tolist(),
            "inner_splits": [{"train_relative_positions": a.tolist(), "validation_relative_positions": b.tolist()}
                             for a, b in inner.split(development.iloc[train], y.iloc[train])],
        })
    final = StratifiedKFold(config["inner_folds"], shuffle=True, random_state=config["inner_seed"])
    return {"outer": folds, "final_inner": [
        {"train_relative_positions": a.tolist(), "validation_relative_positions": b.tolist()}
        for a, b in final.split(development, y)
    ]}


def prepare():
    if (PROTOCOL / "manifest.json").exists():
        verify()
        print("Existing manifest verified; it was not regenerated.")
        return
    config = read_json(PROTOCOL / "config.json")
    development = development_data(config)
    if sha256(ROOT / config["split_snapshot"]) != sha256(ROOT / config["split_assignments"]):
        raise ValueError("Tracked split snapshot differs from the original assignments")
    ids_path = PROTOCOL / "development_ids.csv"
    development[[config["id_column"]]].to_csv(ids_path, index=False)
    write_json(PROTOCOL / "folds.json", fold_manifest(development, config))
    packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions() if dist.metadata["Name"]}
    (ROOT / "requirements-lock.txt").write_text(
        "".join(f"{name}=={version}\n" for name, version in sorted(packages.items(), key=lambda pair: pair[0].lower())),
        encoding="utf-8",
    )
    relative_files = [config["dataset"], config["split_assignments"], config["split_snapshot"],
                      "protocol/protocol-v1.docx", "protocol/config.json", "protocol/development_ids.csv", "protocol/folds.json",
                      "requirements-lock.txt"]
    write_json(PROTOCOL / "manifest.json", {
        "protocol": config["version"], "versions": versions(),
        "hashes": {relative: sha256(ROOT / relative) for relative in relative_files},
        "development_rows": len(development), "excluded_rows": config["excluded_rows"],
        "class_counts": development[config["target"]].value_counts().to_dict(),
        "ordering": "Original CSV row order, filtered by saved train membership; no sorting or reshuffling",
        "open_items": config["open_items"],
    })
    print("Manifest, ordered IDs, all outer/inner folds and dependency lock prepared. No models trained.")


def verify():
    manifest = read_json(PROTOCOL / "manifest.json")
    for relative, expected in manifest["hashes"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Frozen input changed: {relative}")
    if versions() != manifest["versions"]:
        raise ValueError("Runtime versions differ from the frozen manifest")
    config = read_json(PROTOCOL / "config.json")
    development = development_data(config)
    ids = pd.read_csv(PROTOCOL / "development_ids.csv")[config["id_column"]].tolist()
    if development[config["id_column"]].tolist() != ids:
        raise ValueError("Development membership or processing order changed")
    return config, development, manifest


def require_freeze():
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(ROOT), *arguments], text=True).strip()
    try:
        tag_commit = git("rev-parse", "protocol-v1^{commit}")
        if tag_commit != git("rev-parse", "HEAD"):
            raise RuntimeError("HEAD is not the protocol-v1 commit")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError("Tracked files changed after the freeze")
        # Prevent untracked executable code from silently changing the run.
        untracked = git("ls-files", "--others", "--exclude-standard", "src", "main.py", "protocol", "tests")
        if untracked:
            raise RuntimeError("Untracked code/protocol files exist; commit them before the freeze")
        return tag_commit
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Commit the approved protocol/config/code and tag protocol-v1 before training") from error
