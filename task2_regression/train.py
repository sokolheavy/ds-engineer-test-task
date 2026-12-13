"""Validate the model, train it on all labelled data and save it."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from regression import (
    HOLDOUT_SHARE,
    MODEL_FEATURES,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET,
    TRAIN_PATH,
    build_model,
    load_data,
)


def evaluate(model: BaseEstimator, data: pd.DataFrame) -> tuple[float, float]:
    """Measure RMSE with 5-fold cross-validation and on a held-out part of the data.

    Args:
        model: Untrained scikit-learn regressor.
        data: Labelled data.

    Returns:
        The mean cross-validation RMSE and the hold-out RMSE.
    """
    development, holdout = train_test_split(
        data, test_size=HOLDOUT_SHARE, random_state=RANDOM_STATE
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(
        model,
        development[MODEL_FEATURES],
        development[TARGET],
        cv=folds,
        scoring="neg_root_mean_squared_error",
    )

    model.fit(development[MODEL_FEATURES], development[TARGET])
    holdout_predictions = model.predict(holdout[MODEL_FEATURES])
    return -scores.mean(), root_mean_squared_error(holdout[TARGET], holdout_predictions)


def describe_formula(model: Pipeline) -> str:
    """Write the trained model as a formula.

    Args:
        model: Trained pipeline from ``build_model``.

    Returns:
        The formula with rounded coefficients.
    """
    regression = model.named_steps["regression"]
    x6, x6_squared, x7 = regression.coef_
    return (
        f"target = {x6_squared:.6f} * x6^2 {x6:+.6f} * x6 {x7:+.6f} * x7 "
        f"{regression.intercept_:+.6f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run training from the command line.

    Args:
        argv: Command-line arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The exit code: 0 on success, 1 if a file cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRAIN_PATH, help="labelled CSV file")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="where to save the model")
    args = parser.parse_args(argv)

    try:
        data = load_data(args.data, [*MODEL_FEATURES, TARGET])

        print(f"{'RMSE':<20}{'5-fold CV':>12}{'Hold-out':>12}")
        for name, candidate in [("Mean baseline", DummyRegressor()), ("Model", build_model())]:
            cv_rmse, holdout_rmse = evaluate(candidate, data)
            print(f"{name:<20}{cv_rmse:>12.3g}{holdout_rmse:>12.3g}")

        # Validation is finished, so the final model can use every labelled row.
        model = build_model().fit(data[MODEL_FEATURES], data[TARGET])
        print(f"\nTrained on {len(data):,} rows: {describe_formula(model)}")

        joblib.dump(model, args.model)
        print(f"Model saved to {args.model}")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
