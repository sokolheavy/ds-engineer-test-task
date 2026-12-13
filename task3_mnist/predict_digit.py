"""Classify a 28x28 image of a digit from the command line."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from digit_classifier import ALGORITHMS, DigitClassifier


def load_image(path: Path) -> np.ndarray:
    """Read an image file as grayscale.

    Args:
        path: Image file.

    Returns:
        Array of shape (height, width, 1) with values from 0 to 255.
    """
    with Image.open(path) as image:
        return np.array(image.convert("L"))[:, :, np.newaxis]


def main(argv: Sequence[str] | None = None) -> int:
    """Run prediction from the command line.

    Args:
        argv: Command-line arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The exit code: 0 on success, 1 if the image cannot be used.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="28x28 image, light digit on a dark background")
    parser.add_argument("--algorithm", choices=list(ALGORITHMS), default="cnn")
    args = parser.parse_args(argv)

    try:
        print(DigitClassifier(args.algorithm).predict(load_image(args.image)))
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
