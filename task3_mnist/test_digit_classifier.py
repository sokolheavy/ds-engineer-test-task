"""Tests for Task 3. Run ``pytest`` from the repository root."""

from pathlib import Path

import numpy as np
import pytest
import torch

import predict_digit
from digit_classifier import ALGORITHMS, DigitClassificationInterface, DigitClassifier
from digit_classifier.cnn import CNNDigitClassifier
from digit_classifier.random_forest import RandomForestDigitClassifier
from digit_classifier.random_model import RandomDigitClassifier

EXAMPLES_DIR = Path(__file__).parent / "examples"


@pytest.fixture
def image():
    """Image where every pixel has a different value, scaled to the range from 0 to 1."""
    return np.linspace(0, 1, 784, dtype=np.float32).reshape(28, 28, 1)


def test_required_algorithms_are_available():
    """The three algorithms from the task are registered."""
    assert {"cnn", "rf", "rand"} <= set(ALGORITHMS)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float32, np.float64])
def test_every_algorithm_returns_one_integer(algorithm, dtype):
    """The output has the same type for all algorithms and pixel types."""
    prediction = DigitClassifier(algorithm).predict(np.zeros((28, 28, 1), dtype=dtype))
    assert type(prediction) is int
    assert 0 <= prediction <= 9


@pytest.mark.parametrize("algorithm", ["cnn", "rf"])
@pytest.mark.parametrize("digit", range(10))
def test_trained_models_recognise_example_digits(algorithm, digit):
    """Trained models classify MNIST test images, with both pixel ranges."""
    pixels = predict_digit.load_image(EXAMPLES_DIR / f"{digit}.png")
    classifier = DigitClassifier(algorithm)
    assert classifier.predict(pixels) == digit
    assert classifier.predict(pixels / 255) == digit


def test_cnn_input_is_a_28x28x1_tensor(image):
    """The CNN receives a tensor with the original shape and values."""
    model_input = CNNDigitClassifier().prepare_input(image)
    assert isinstance(model_input, torch.Tensor)
    assert model_input.shape == (28, 28, 1)
    np.testing.assert_array_equal(model_input.numpy(), image)


def test_random_forest_input_is_a_vector_of_784_pixels(image):
    """The Random Forest receives the rows of the image one after another."""
    model_input = RandomForestDigitClassifier().prepare_input(image)
    assert model_input.shape == (784,)
    np.testing.assert_array_equal(model_input[28:56], image[1, :, 0])


def test_random_model_input_is_the_10x10_center_crop(image):
    """The crop leaves out 9 pixels on each side."""
    model_input = RandomDigitClassifier().prepare_input(image)
    np.testing.assert_array_equal(model_input, image[9:19, 9:19, 0])


def test_random_model_returns_all_digits_and_supports_a_seed():
    """Predictions cover all digits and repeat with the same seed."""
    crop = np.zeros((10, 10))
    first, second = RandomDigitClassifier(seed=0), RandomDigitClassifier(seed=0)
    predictions = [first.predict(crop) for _ in range(200)]
    assert set(predictions) == set(range(10))
    assert predictions == [second.predict(crop) for _ in range(200)]


def test_unknown_algorithm_is_rejected():
    """The error lists the available algorithms."""
    with pytest.raises(ValueError, match="unknown algorithm 'svm', expected one of: cnn, rf, rand"):
        DigitClassifier("svm")


@pytest.mark.parametrize(
    ("invalid_image", "error", "message"),
    [
        pytest.param([[0]], TypeError, "NumPy array, got list", id="list"),
        pytest.param(np.zeros((28, 28)), ValueError, r"got \(28, 28\)", id="no channel"),
        pytest.param(np.zeros((1, 28, 28)), ValueError, r"got \(1, 28, 28\)", id="channel first"),
        pytest.param(np.full((28, 28, 1), "0"), TypeError, "integers or floats", id="text"),
        pytest.param(
            np.full((28, 28, 1), 256), ValueError, "from 0 to 255", id="integer above 255"
        ),
        pytest.param(np.full((28, 28, 1), -1), ValueError, "from 0 to 255", id="negative"),
        pytest.param(np.full((28, 28, 1), 255.0), ValueError, "from 0 to 1", id="float above 1"),
        pytest.param(np.full((28, 28, 1), np.nan), ValueError, "from 0 to 1", id="nan"),
    ],
)
def test_invalid_image_is_rejected(invalid_image, error, message):
    """An image that breaks the contract raises an error that says what is wrong."""
    with pytest.raises(error, match=message):
        DigitClassifier("rand").predict(invalid_image)


@pytest.mark.parametrize(
    ("model_class", "wrong_input", "expected_shape"),
    [
        (CNNDigitClassifier, torch.zeros(1, 28, 28), r"\(28, 28, 1\), got \(1, 28, 28\)"),
        (RandomForestDigitClassifier, np.zeros((28, 28)), r"\(784,\), got \(28, 28\)"),
        (RandomDigitClassifier, np.zeros((28, 28)), r"\(10, 10\), got \(28, 28\)"),
    ],
)
def test_models_check_the_shape_of_their_input(model_class, wrong_input, expected_shape):
    """A model that is used directly also rejects a wrong input."""
    with pytest.raises(ValueError, match=f"must have shape {expected_shape}"):
        model_class().predict(wrong_input)


def test_training_is_not_implemented():
    """The task asks for an exception instead of training."""
    with pytest.raises(NotImplementedError):
        DigitClassifier("rand").train(np.zeros((1, 28, 28, 1)), np.zeros(1))


def test_incomplete_model_cannot_be_created():
    """The interface forces new models to implement both methods."""

    class IncompleteModel(DigitClassificationInterface):
        """Model without ``predict``."""

        def prepare_input(self, image):
            """Return the image unchanged."""
            return image

    with pytest.raises(TypeError, match="predict"):
        IncompleteModel()


def test_new_algorithm_only_needs_to_be_registered(monkeypatch):
    """A model from another developer works without changes in DigitClassifier."""

    class AlwaysSeven(DigitClassificationInterface):
        """Model that always returns 7."""

        def prepare_input(self, image):
            """Return the image unchanged."""
            return image

        def predict(self, model_input):
            """Return 7."""
            return 7

    monkeypatch.setitem(ALGORITHMS, "seven", AlwaysSeven)
    assert DigitClassifier("seven").predict(np.zeros((28, 28, 1))) == 7


@pytest.mark.parametrize("algorithm", ["cnn", "rf"])
def test_command_line_prints_the_digit(algorithm, capsys):
    """The script prints only the predicted digit."""
    assert predict_digit.main([str(EXAMPLES_DIR / "7.png"), "--algorithm", algorithm]) == 0
    assert capsys.readouterr().out == "7\n"


@pytest.mark.parametrize("content", [None, b"not an image"], ids=["missing file", "invalid file"])
def test_command_line_reports_errors(content, capsys, tmp_path):
    """A bad file gives a message and exit code 1 instead of a traceback."""
    path = tmp_path / "digit.png"
    if content is not None:
        path.write_bytes(content)
    assert predict_digit.main([str(path)]) == 1
    assert capsys.readouterr().err.startswith("Error: ")
