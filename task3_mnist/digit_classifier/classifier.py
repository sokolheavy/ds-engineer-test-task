"""Single entry point for all digit classification algorithms."""

from typing import Any

import numpy as np

from digit_classifier.cnn import CNNDigitClassifier
from digit_classifier.interface import IMAGE_SHAPE, DigitClassificationInterface
from digit_classifier.random_forest import RandomForestDigitClassifier
from digit_classifier.random_model import RandomDigitClassifier
from digit_classifier.validation import check_shape

# To add an algorithm, implement DigitClassificationInterface and register it here.
ALGORITHMS: dict[str, type[DigitClassificationInterface[Any]]] = {
    "cnn": CNNDigitClassifier,
    "rf": RandomForestDigitClassifier,
    "rand": RandomDigitClassifier,
}


class DigitClassifier:
    """Digit classifier with the same input and output for every algorithm."""

    def __init__(self, algorithm: str) -> None:
        """Create the model for the chosen algorithm.

        Args:
            algorithm: One of the ``ALGORITHMS`` keys: "cnn", "rf" or "rand".

        Raises:
            ValueError: If the algorithm is unknown.
        """
        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"unknown algorithm {algorithm!r}, expected one of: {', '.join(ALGORITHMS)}"
            )
        self._model = ALGORITHMS[algorithm]()

    def predict(self, image: np.ndarray) -> int:
        """Classify one image.

        Args:
            image: Array of shape (28, 28, 1) with a light digit on a dark
                background, as in MNIST. Pixels are integers from 0 to 255 or
                floats from 0 to 1.

        Returns:
            The digit, from 0 to 9.

        Raises:
            TypeError: If the image is not a NumPy array of numbers.
            ValueError: If the image has a wrong shape or pixel values.
        """
        model_input = self._model.prepare_input(_normalize(image))
        return self._model.predict(model_input)

    def train(self, images: np.ndarray, labels: np.ndarray) -> None:
        """Training is not supported by this class.

        Args:
            images: Training images.
            labels: Correct digits.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("DigitClassifier supports only prediction")


def _normalize(image: np.ndarray) -> np.ndarray:
    """Check an image and scale its pixels to the range from 0 to 1.

    Args:
        image: Array passed to ``DigitClassifier.predict``.

    Returns:
        A float32 copy of the image.

    Raises:
        TypeError: If the image is not a NumPy array of numbers.
        ValueError: If the image has a wrong shape or pixel values.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a NumPy array, got {type(image).__name__}")
    check_shape("image", image.shape, IMAGE_SHAPE)

    if np.issubdtype(image.dtype, np.integer):
        max_value = 255
    elif np.issubdtype(image.dtype, np.floating):
        max_value = 1
    else:
        raise TypeError(f"image must contain integers or floats, got {image.dtype}")

    # Written this way, the check also fails for NaN.
    if not (image.min() >= 0 and image.max() <= max_value):
        raise ValueError(
            f"{image.dtype} pixels must be from 0 to {max_value}, "
            f"got values from {image.min()} to {image.max()}"
        )
    return image.astype(np.float32) / max_value
