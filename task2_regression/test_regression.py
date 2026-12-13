"""Tests for Task 2. They use generated data, so the original CSV files are not needed."""

import joblib
import numpy as np
import pandas as pd
import pytest

import predict
import train
from regression import MODEL_FEATURES, MODEL_PATH, PREDICTIONS_PATH, TARGET, build_model, load_data


@pytest.fixture
def labelled_data():
    """Small data set with the structure found in the EDA and one irrelevant column."""
    generator = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "0": generator.integers(0, 500, 200),
            "6": generator.uniform(-10, 10, 200),
            "7": generator.uniform(0, 1, 200),
        }
    )
    data[TARGET] = data["6"] ** 2 + data["7"]
    return data


def test_model_learns_the_relationship(labelled_data):
    """The model predicts rows it has not seen."""
    seen, unseen = labelled_data[:150], labelled_data[150:]
    model = build_model().fit(seen, seen[TARGET])
    np.testing.assert_allclose(model.predict(unseen), unseen[TARGET], atol=1e-9)


def test_model_learns_coefficients_from_the_data(labelled_data):
    """The coefficients are not hard-coded: a different formula is learned as well."""
    target = 3 * labelled_data["6"] ** 2 - 2 * labelled_data["6"] + 5 * labelled_data["7"] + 1
    model = build_model().fit(labelled_data, target)
    np.testing.assert_allclose(model.predict(labelled_data), target, atol=1e-9)


def test_train_then_predict(labelled_data, tmp_path, capsys):
    """The two scripts work together and keep the row order."""
    train_path, test_path = tmp_path / "train.csv", tmp_path / "test.csv"
    model_path, output_path = tmp_path / "model.joblib", tmp_path / "predictions.csv"
    labelled_data.to_csv(train_path, index=False)
    labelled_data.drop(columns=TARGET).to_csv(test_path, index=False)

    assert train.main(["--data", str(train_path), "--model", str(model_path)]) == 0
    assert "Mean baseline" in capsys.readouterr().out

    arguments = ["--data", test_path, "--model", model_path, "--output", output_path]
    assert predict.main([str(argument) for argument in arguments]) == 0
    predictions = pd.read_csv(output_path)
    assert list(predictions.columns) == [TARGET]
    np.testing.assert_allclose(predictions[TARGET], labelled_data[TARGET], atol=1e-9)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        pytest.param("6\n1\n", "missing columns: 7", id="missing column"),
        pytest.param("6,7\n", "no data rows", id="header only"),
        pytest.param("6,7\n1,\n", "'7' contains missing or infinite", id="missing value"),
        pytest.param("6,7\ninf,1\n", "'6' contains missing or infinite", id="infinite value"),
        pytest.param("6,7\nabc,1\n", "'6' contains non-numeric", id="text value"),
        pytest.param("", "No columns", id="empty file"),
    ],
)
def test_load_data_rejects_invalid_files(content, message, tmp_path):
    """A file that the model cannot use raises an error that says what is wrong."""
    path = tmp_path / "data.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_data(path, MODEL_FEATURES)


@pytest.mark.parametrize("script", [train, predict])
def test_scripts_report_a_missing_file(script, tmp_path, capsys):
    """A missing file gives a message and exit code 1 instead of a traceback."""
    assert script.main(["--data", str(tmp_path / "missing.csv")]) == 1
    assert capsys.readouterr().err.startswith("Error: ")


def test_saved_model_works(labelled_data):
    """The model stored in the repository loads and gives correct predictions."""
    model = joblib.load(MODEL_PATH)
    predictions = model.predict(labelled_data[MODEL_FEATURES])
    np.testing.assert_allclose(predictions, labelled_data[TARGET], atol=1e-9)


def test_saved_predictions_are_complete():
    """The submitted file has one finite prediction for each of the 10,000 test rows."""
    predictions = pd.read_csv(PREDICTIONS_PATH)
    assert list(predictions.columns) == [TARGET]
    assert len(predictions) == 10_000
    assert np.isfinite(predictions[TARGET]).all()
