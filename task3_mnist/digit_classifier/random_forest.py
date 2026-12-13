"""Random Forest classifier."""

from pathlib import Path

import joblib
import numpy as np

from digit_classifier.interface import IMAGE_SHAPE, DigitClassificationInterface
from digit_classifier.validation import check_shape

RANDOM_FOREST_PATH = Path(__file__).parent / "weights" / "random_forest.joblib"
PIXEL_COUNT = IMAGE_SHAPE[0] * IMAGE_SHAPE[1]


class RandomForestDigitClassifier(DigitClassificationInterface[np.ndarray]):
    """Random Forest that takes a 1-D array with 784 pixels."""

    def __init__(self, model_path: Path = RANDOM_FOREST_PATH) -> None:
        """Load the trained forest.

        Args:
            model_path: File created by ``train_models.py``. Use only files that
                you trust, because joblib can run code when it loads them.
        """
        self._forest = joblib.load(model_path)

    def prepare_input(self, image: np.ndarray) -> np.ndarray:
        """Flatten an image.

        Args:
            image: Array of shape (28, 28, 1).

        Returns:
            Array of shape (784,).
        """
        return image.reshape(-1)

    def predict(self, model_input: np.ndarray) -> int:
        """Classify one image.

        Args:
            model_input: Array of shape (784,).

        Returns:
            The digit chosen by the forest.

        Raises:
            ValueError: If the input has a wrong shape.
        """
        check_shape("Random Forest input", model_input.shape, (PIXEL_COUNT,))
        return int(self._forest.predict(model_input.reshape(1, -1))[0])
