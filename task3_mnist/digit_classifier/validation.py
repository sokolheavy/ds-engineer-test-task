"""Input checks shared by the classifier and the models."""

from collections.abc import Sequence


def check_shape(name: str, shape: Sequence[int], expected: tuple[int, ...]) -> None:
    """Check the shape of an array or a tensor.

    Args:
        name: What is checked, for the error message.
        shape: Actual shape.
        expected: Required shape.

    Raises:
        ValueError: If the shapes are different.
    """
    if tuple(shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(shape)}")
