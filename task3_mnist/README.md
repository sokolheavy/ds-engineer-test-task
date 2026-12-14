# Task 3. MNIST classifier

`DigitClassifier` takes the name of an algorithm and predicts the digit on an image. You can switch the
algorithm, and the input and output stay the same.

| Algorithm | Model | Model input | Test accuracy |
| --- | --- | --- | --- |
| `cnn` | Convolutional neural network (PyTorch) | tensor 28x28x1 | 98.4% |
| `rf` | Random Forest (scikit-learn) | 1-D array with 784 pixels | 96.1% |
| `rand` | Random digit | 10x10 center crop | about 10% |

I measured the accuracy on the 10,000 MNIST test images. The task is about the design and not the
quality, so I only compared a few model sizes and kept small ones. I compared them on the same test
images, so the accuracy can be slightly optimistic. Both trained models are in the repository and take
less than 5 MB together.

## How to run

Install the dependencies from the [main README](../README.md#setup) and run everything from the
repository root.

```bash
python task3_mnist/predict_digit.py task3_mnist/examples/7.png                   # cnn by default
python task3_mnist/predict_digit.py task3_mnist/examples/7.png --algorithm rf
```

The script prints the digit.

```
7
```

You can also use the class from Python, inside the `task3_mnist` folder.

```python
import numpy as np

from digit_classifier import DigitClassifier

image = np.zeros((28, 28, 1), dtype=np.uint8)
digit = DigitClassifier("cnn").predict(image)  # int from 0 to 9
```

The image is a NumPy array of shape `(28, 28, 1)` with a light digit on a dark background, as in MNIST.
Pixels are integers from 0 to 255 or floats from 0 to 1. If the shape, type or
pixel range is wrong, you get an error that says what to fix. `train` raises `NotImplementedError`, as
the task asks.

## Design

`DigitClassificationInterface` has two methods. `prepare_input` converts the image to the format of the
model, and `predict` returns the digit. Each model knows its own input format, so `DigitClassifier` only
checks the image and calls these two methods. The models also check the shape of their input, so they
are safe to use directly.

To add a model, implement the interface and add the class to `ALGORITHMS` in `classifier.py`. Nothing
else has to change, and the new name also works in `predict_digit.py`.

## Possible improvements

A deeper CNN with data augmentation (small rotations and shifts) usually gets above 99% on MNIST. I did
not add it, because the task does not focus on model quality and the code would get more complex. It
would be a new class with the same interface, so `DigitClassifier` would stay the same.

## Training

The trained models are already in the repository, so you can skip this step. The script downloads MNIST
to `task3_mnist/data`, trains both models, saves them and prints the accuracy. It takes about a minute
on a laptop.

```bash
python task3_mnist/train_models.py
```

## Tests

```bash
python -m pytest task3_mnist
```

You do not need MNIST for the tests. They use ten images from the MNIST test set, which are in
`examples`.

## Files

| File | Description |
| --- | --- |
| `digit_classifier/interface.py` | `DigitClassificationInterface` |
| `digit_classifier/cnn.py` | CNN |
| `digit_classifier/random_forest.py` | Random Forest |
| `digit_classifier/random_model.py` | Random model |
| `digit_classifier/classifier.py` | `DigitClassifier` and the list of algorithms |
| `digit_classifier/validation.py` | Shape check shared by the classifier and the models |
| `digit_classifier/weights/` | Trained models |
| `predict_digit.py` | Prediction from the command line |
| `train_models.py` | Training of the CNN and the Random Forest |
| `test_digit_classifier.py` | Tests |
