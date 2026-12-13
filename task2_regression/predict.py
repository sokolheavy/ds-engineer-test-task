"""Predict the target for a CSV file with the trained model."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd

from regression import MODEL_FEATURES, MODEL_PATH, PREDICTIONS_PATH, TARGET, TEST_PATH, load_data


def main(argv: Sequence[str] | None = None) -> int:
    """Run inference from the command line.

    The output has one ``target`` column and keeps the row order of the input.

    Args:
        argv: Command-line arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The exit code: 0 on success, 1 if a file cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TEST_PATH, help="CSV file with features")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="model from train.py")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_PATH, help="output CSV file")
    args = parser.parse_args(argv)

    try:
        data = load_data(args.data, MODEL_FEATURES)
        # joblib files can run code when loaded: use only models you trained yourself.
        model = joblib.load(args.model)
        predictions = pd.DataFrame({TARGET: model.predict(data[MODEL_FEATURES])})
        predictions.to_csv(args.output, index=False)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"{len(predictions):,} predictions saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
