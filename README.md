# DS Engineer Test Task

Solutions to three tasks. Each folder has its own README with details.

| Task | Solution | Result |
| --- | --- | --- |
| [1. Counting islands](task1_islands/) | Breadth-first search (BFS) | O(M·N) time and memory |
| [2. Regression on tabular data](task2_regression/) | EDA and linear regression with one engineered feature | Hold-out RMSE 4e-14, baseline 29.0 |
| [3. MNIST classifier (OOP)](task3_mnist/) | One interface for a CNN, a Random Forest and a random model | Test accuracy 98.4% (CNN) and 96.1% (Random Forest) |

## Setup

Requires Python 3.12 or newer.

```bash
git clone https://github.com/sokolheavy/ds-engineer-test-task.git
cd ds-engineer-test-task
python3 -m venv .venv            # or python3.12, if python3 is older
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Linux, install the CPU version of PyTorch before `requirements.txt` to avoid the large GPU download.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

## How to run

Run all commands from the repository root.

### Task 1

Prints the number of islands on a map.

```bash
python task1_islands/islands.py task1_islands/examples/example_1.txt
```

### Task 2

The analysis and conclusions are in [eda.ipynb](task2_regression/eda.ipynb), and the predictions for
the test file are in [predictions.csv](task2_regression/predictions.csv).

The data is not in the repository. Copy `train.csv` and `hidden_test.csv` to `task2_regression/data/`
before running the scripts.

```bash
python task2_regression/train.py      # prints the metrics and saves the model
python task2_regression/predict.py    # saves predictions.csv
```

### Task 3

Predicts the digit on an image. The algorithm is `cnn`, `rf` or `rand`. The trained models are in the
repository, so it works right after the setup.

```bash
python task3_mnist/predict_digit.py task3_mnist/examples/7.png --algorithm cnn
```

## Tests

Run the tests for all three tasks. The CSV files and MNIST are not required.

```bash
pytest
```
