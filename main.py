"""PyCharm entry point: inspect the data, or run the model comparison."""

import argparse

from src.data import inspect_data
from src.evaluation import run
from src.reproducibility import prepare, verify


def main():
    parser = argparse.ArgumentParser(description="Synthetic diabetes risk project")
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--train", action="store_true", help="Run frozen nested CV and final primary refits")
    commands.add_argument("--prepare", action="store_true", help="Prepare data manifest and folds without model training")
    commands.add_argument("--check", action="store_true", help="Verify frozen data/configuration/runtime")
    commands.add_argument("--predict", metavar="INPUT_JSON", help="Predict with both saved primary pipelines")
    args = parser.parse_args()
    if args.train:
        run()
    elif args.prepare:
        prepare()
    elif args.check:
        config, development, manifest = verify()
        print(f"Verified {len(development)} development records; 3,000 excluded. Versions: {manifest['versions']}")
    elif args.predict:
        import json
        from pathlib import Path
        from src.predict import predict_record
        record = json.loads(Path(args.predict).read_text(encoding="utf-8"))
        print(json.dumps([predict_record(record, name) for name in
                          ["naive_bayes", "logistic_regression"]], indent=2))
    else:
        inspect_data()


if __name__ == "__main__":
    main()
