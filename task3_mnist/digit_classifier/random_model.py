"""Model that returns a random digit."""

import numpy as np

from digit_classifier.interface import DIGIT_COUNT, DigitClassificationInterface
from digit_classifier.validation import check_shape

CROP_SIZE = 10


class RandomDigitClassifier(DigitClassificationInterface[np.ndarray]):
    """Random model that takes the 10x10 center crop of an image."""

    def __init__(self, seed: int | None = None) -> None:
        """Create the random number generator.

        Args:
            seed: Makes the sequence of predictions reproducible.
        """
        self._generator = np.random.default_rng(seed)

    def prepare_input(self, image: np.ndarray) -> np.ndarray:
        """Cut out the center of an image.

        Args:
            image: Array of shape (28, 28, 1).

        Returns:
            Array of shape (10, 10).
        """
        top = (image.shape[0] - CROP_SIZE) // 2
        left = (image.shape[1] - CROP_SIZE) // 2
        return image[top : top + CROP_SIZE, left : left + CROP_SIZE, 0]

    def predict(self, model_input: np.ndarray) -> int:
        """Return a random digit.

        Args:
            model_input: Array of shape (10, 10). Its values do not matter.

        Returns:
            A digit from 0 to 9, all equally likely.

        Raises:
            ValueError: If the input has a wrong shape.
        """
        check_shape("random model input", model_input.shape, (CROP_SIZE, CROP_SIZE))
        return int(self._generator.integers(DIGIT_COUNT))
