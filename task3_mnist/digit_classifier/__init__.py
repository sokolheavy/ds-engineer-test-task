"""Handwritten digit classification with interchangeable algorithms."""

from digit_classifier.classifier import ALGORITHMS, DigitClassifier
from digit_classifier.interface import DigitClassificationInterface

__all__ = ["ALGORITHMS", "DigitClassificationInterface", "DigitClassifier"]
