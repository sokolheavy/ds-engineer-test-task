"""Train the CNN and the Random Forest on MNIST and save them for DigitClassifier."""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from digit_classifier import ALGORITHMS, DigitClassifier
from digit_classifier.cnn import CNN_WEIGHTS_PATH, DigitNetwork
from digit_classifier.interface import IMAGE_SHAPE
from digit_classifier.random_forest import RANDOM_FOREST_PATH

DATA_DIR = Path(__file__).parent / "data"
TRAIN_SIZE = 60_000
RANDOM_STATE = 42


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    """Download MNIST, or read it from ``DATA_DIR`` if it is already there.

    Returns:
        Images of shape (70000, 28, 28, 1) with values from 0 to 1, and labels.
        The first 60,000 rows are the standard training set.
    """
    pixels, labels = fetch_openml(
        "mnist_784", version=1, as_frame=False, return_X_y=True, data_home=DATA_DIR
    )
    images = pixels.reshape(-1, *IMAGE_SHAPE).astype(np.float32) / 255
    return images, labels.astype(np.int64)


def train_cnn(images: np.ndarray, labels: np.ndarray, epochs: int = 5) -> DigitNetwork:
    """Train the CNN.

    Args:
        images: Training images of shape (N, 28, 28, 1).
        labels: Correct digits.
        epochs: Number of passes over the data.

    Returns:
        The trained network.
    """
    torch.manual_seed(RANDOM_STATE)
    network = DigitNetwork()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    loss_function = nn.CrossEntropyLoss()
    inputs = torch.from_numpy(images).permute(0, 3, 1, 2)
    targets = torch.from_numpy(labels)

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in torch.randperm(len(inputs)).split(128):
            optimizer.zero_grad()
            loss = loss_function(network(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(f"CNN epoch {epoch}/{epochs}, loss {total_loss / len(inputs):.4f}")

    return network


def train_random_forest(images: np.ndarray, labels: np.ndarray) -> RandomForestClassifier:
    """Train the Random Forest.

    Args:
        images: Training images of shape (N, 28, 28, 1).
        labels: Correct digits.

    Returns:
        The trained forest.
    """
    # A small forest keeps the saved file under 5 MB.
    forest = RandomForestClassifier(
        n_estimators=30, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
    )
    forest.fit(images.reshape(len(images), -1), labels)
    # Starting threads takes longer than predicting a single image.
    return forest.set_params(n_jobs=1)


def measure_accuracy(algorithm: str, images: np.ndarray, labels: np.ndarray) -> float:
    """Measure the accuracy of an algorithm through the public interface.

    Args:
        algorithm: Name accepted by ``DigitClassifier``.
        images: Test images of shape (N, 28, 28, 1).
        labels: Correct digits.

    Returns:
        The share of correct predictions.
    """
    classifier = DigitClassifier(algorithm)
    predictions = np.array([classifier.predict(image) for image in images])
    return float((predictions == labels).mean())


def main() -> None:
    """Train and save both models, then print the test accuracy of all algorithms."""
    images, labels = load_mnist()
    train_images, test_images = images[:TRAIN_SIZE], images[TRAIN_SIZE:]
    train_labels, test_labels = labels[:TRAIN_SIZE], labels[TRAIN_SIZE:]

    torch.save(train_cnn(train_images, train_labels).state_dict(), CNN_WEIGHTS_PATH)
    joblib.dump(train_random_forest(train_images, train_labels), RANDOM_FOREST_PATH, compress=3)

    for algorithm in ALGORITHMS:
        accuracy = measure_accuracy(algorithm, test_images, test_labels)
        print(f"{algorithm:<5} test accuracy {accuracy:.1%}")


if __name__ == "__main__":
    main()
