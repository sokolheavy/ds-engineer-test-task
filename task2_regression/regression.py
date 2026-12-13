"""Data loading and model definition shared by training, inference and the notebook."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

TASK_DIR = Path(__file__).resolve().parent
TRAIN_PATH = TASK_DIR / "data" / "train.csv"
TEST_PATH = TASK_DIR / "data" / "hidden_test.csv"
MODEL_PATH = TASK_DIR / "model.joblib"
PREDICTIONS_PATH = TASK_DIR / "predictions.csv"

TARGET = "target"
# The EDA shows that the target depends on these two features only (see eda.ipynb).
QUADRATIC_FEATURE = "6"
LINEAR_FEATURE = "7"
MODEL_FEATURES = [QUADRATIC_FEATURE, LINEAR_FEATURE]

# Shared by the notebook and train.py, so both hold out the same rows.
HOLDOUT_SHARE = 0.2
RANDOM_STATE = 42


def load_data(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    """Read a CSV file and check the columns that the model relies on.

    Args:
        path: CSV file with a header.
        required_columns: Columns that must exist and hold only finite numbers.

    Returns:
        All columns of the file.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is empty or a required column is missing or invalid.
    """
    data = pd.read_csv(path)

    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError(f"{path}: no data rows")

    for column in required_columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"{path}: column {column!r} contains non-numeric values")
        if not np.isfinite(data[column]).all():
            raise ValueError(f"{path}: column {column!r} contains missing or infinite values")

    return data


def build_model() -> Pipeline:
    """Create the untrained model: linear regression on x6, x6 squared and x7.

    Only the shape of the relationship comes from the EDA. The coefficients,
    including the one for plain x6, are learned from the data.

    Returns:
        A pipeline that accepts a data frame and ignores all other columns.
    """
    features = ColumnTransformer(
        [
            ("quadratic", PolynomialFeatures(degree=2, include_bias=False), [QUADRATIC_FEATURE]),
            ("linear", "passthrough", [LINEAR_FEATURE]),
        ]
    )
    return Pipeline([("features", features), ("regression", LinearRegression())])
