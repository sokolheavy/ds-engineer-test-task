"""Interface that every digit classification model implements."""

from abc import ABC, abstractmethod

import numpy as np

IMAGE_SHAPE = (28, 28, 1)
DIGIT_COUNT = 10


class DigitClassificationInterface[ModelInput](ABC):
    """Base class for digit classification models.

    Models need different inputs, so each one converts the common image format
    to its own. ``ModelInput`` is the type that the model works with.
    """

    @abstractmethod
    def prepare_input(self, image: np.ndarray) -> ModelInput:
        """Convert an image to the input of this model.

        Args:
            image: Array of shape (28, 28, 1) with float32 values from 0 to 1.

        Returns:
            The input for ``predict``.
        """

    @abstractmethod
    def predict(self, model_input: ModelInput) -> int:
        """Classify one prepared image.

        Args:
            model_input: Result of ``prepare_input``.

        Returns:
            The digit, from 0 to 9.
        """
