"""Reviewer entry point; keeps the frozen training implementation unchanged."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
FROZEN = "b6905b4746508ca81aa7764808d2f3205e120d51"
REPOSITORY = "https://github.com/shadenimreizeiq/diabetes-risk-nb-lr.git"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_environment():
    expected = load(ROOT / "protocol/manifest.json")["versions"]
    actual = {"python": platform.python_version()}
    for name in expected:
        if name != "python":
            actual[name] = importlib.metadata.version(name)
    if actual != expected:
        raise RuntimeError(f"Use the pinned environment. Expected {expected}; found {actual}")


def check_package():
    manifest = load(ROOT / "REVIEW_PACKAGE_MANIFEST.json")
    for relative, expected in manifest["sha256"].items():
        path = ROOT / relative
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"Missing or changed package file: {relative}")
    print(f"Package integrity verified: {len(manifest['sha256'])} files.", flush=True)


def command(args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def frozen_source():
    bundle = ROOT / "frozen-source.bundle"
    if bundle.is_file():
        return str(bundle)
    if (ROOT / ".git").exists():
        return str(ROOT)
    # A GitHub source ZIP has no Git history; retrieve the immutable tag separately.
    return REPOSITORY


def check_models():
    directory = ROOT / "models/protocol-v1"
    manifest = load(directory / "artifact_manifest.json")
    if manifest["frozen_commit"] != FROZEN:
        raise RuntimeError("Saved models refer to an unexpected frozen source.")
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise RuntimeError(f"Saved model artifact changed: {name}")


def setup():
    expected = load(ROOT / "protocol/manifest.json")["versions"]["python"]
    if platform.python_version() != expected:
        raise RuntimeError(f"Install Python {expected} first (or use the Colab notebook).")
    destination = ROOT / ".review-venv"
    if not destination.exists():
        venv.EnvBuilder(with_pip=True).create(destination)
    interpreter = destination / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    command([str(interpreter), "-m", "pip", "install", "-r", "requirements-lock.txt"])
    command([str(interpreter), "review.py", "check"])
    print(f'Next: "{interpreter}" review.py predict', flush=True)


def reproduce(dataset, workspace, run):
    check_environment()
    dataset = dataset.resolve()
    expected = load(ROOT / "protocol/manifest.json")["hashes"]["data/raw/diabetes_risk.csv"]
    if digest(dataset) != expected:
        raise RuntimeError("Dataset bytes differ from the original frozen CSV.")
    workspace = workspace.resolve()
    if workspace.exists():
        raise RuntimeError("Choose a NEW workspace; existing experiments are never overwritten.")
    command(["git", "clone", "--branch", "protocol-v1", frozen_source(), str(workspace)])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    if commit != FROZEN:
        raise RuntimeError("Unexpected frozen commit.")
    target = workspace / "data/raw/diabetes_risk.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dataset, target)
    split = workspace / "outputs/quick/split_assignments.csv"
    split.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(workspace / "protocol/split_assignments.csv", split)
    # Git does not preserve empty directories; the frozen reporter expects this one.
    (workspace / "reports").mkdir(exist_ok=True)
    command([sys.executable, "main.py", "--check"], workspace)
    command([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], workspace)
    if not run:
        print(f'Prepared, not trained. To train: cd "{workspace}" then "{sys.executable}" main.py --train')
        return
    command([sys.executable, "-u", "main.py", "--train"], workspace)
    status = load(workspace / "outputs/nested_v1/status.json")
    if status["status"] != "complete":
        raise RuntimeError("Training did not complete.")
    command([sys.executable, "main.py", "--predict", "example_input.json"], workspace)
    print(f"Reproduction complete. New results: {workspace / 'outputs/nested_v1'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("setup", help="Install pinned dependencies in a separate environment")
    sub.add_parser("check", help="Check environment, packaged files and saved-model inference")
    predict = sub.add_parser("predict", help="Use both saved models; no dataset or retraining needed")
    predict.add_argument("--input", type=Path, default=ROOT / "example_input.json")
    rerun = sub.add_parser("reproduce", help="Create an isolated frozen checkout and verify it")
    rerun.add_argument("--data", type=Path, required=True)
    rerun.add_argument("--workspace", type=Path, required=True)
    rerun.add_argument("--run", action="store_true", help="Explicitly start the full nested evaluation")
    args = parser.parse_args()
    if (ROOT / "REVIEW_PACKAGE_MANIFEST.json").exists():
        check_package()
    if args.action == "setup":
        setup()
    elif args.action in {"predict", "check"}:
        check_environment()
        check_models()
        from src.predict import predict_record
        record = load(args.input if args.action == "predict" else ROOT / "example_input.json")
        results = [predict_record(record, name) for name in ["naive_bayes", "logistic_regression"]]
        print(json.dumps(results, indent=2, allow_nan=False))
        if args.action == "check":
            print("Saved-model smoke check passed. No raw data required; no training performed.")
    elif args.action == "reproduce":
        reproduce(args.data, args.workspace, args.run)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"ERROR: {error}")
