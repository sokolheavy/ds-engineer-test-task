"""Convolutional neural network."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from digit_classifier.interface import DIGIT_COUNT, IMAGE_SHAPE, DigitClassificationInterface
from digit_classifier.validation import check_shape

CNN_WEIGHTS_PATH = Path(__file__).parent / "weights" / "cnn.pt"


class DigitNetwork(nn.Module):
    """Small CNN with two convolutional blocks and one linear layer."""

    def __init__(self) -> None:
        """Create the layers with random weights."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, DIGIT_COUNT),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute a score for each digit.

        Args:
            images: Batch of shape (N, 1, 28, 28).

        Returns:
            Scores of shape (N, 10).
        """
        scores: torch.Tensor = self.layers(images)
        return scores


class CNNDigitClassifier(DigitClassificationInterface[torch.Tensor]):
    """CNN that takes a 28x28x1 tensor."""

    def __init__(self, weights_path: Path = CNN_WEIGHTS_PATH) -> None:
        """Load the trained network.

        Args:
            weights_path: File created by ``train_models.py``.
        """
        self._network = DigitNetwork()
        self._network.load_state_dict(torch.load(weights_path, weights_only=True))
        self._network.eval()

    def prepare_input(self, image: np.ndarray) -> torch.Tensor:
        """Convert an image to a tensor.

        Args:
            image: Array of shape (28, 28, 1).

        Returns:
            Tensor of shape (28, 28, 1).
        """
        return torch.tensor(image)

    def predict(self, model_input: torch.Tensor) -> int:
        """Classify one image.

        Args:
            model_input: Tensor of shape (28, 28, 1).

        Returns:
            The digit with the highest score.

        Raises:
            ValueError: If the input has a wrong shape.
        """
        check_shape("CNN input", model_input.shape, IMAGE_SHAPE)
        # PyTorch expects a batch with channels first, (1, 1, 28, 28).
        batch = model_input.permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            return int(self._network(batch).argmax())
