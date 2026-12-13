# DS Engineer Test Task

Solutions to three independent tasks, one folder per task.

| Task | Folder | Status |
| --- | --- | --- |
| 1. Counting islands | [task1_islands](task1_islands/) | Done |
| 2. Regression on tabular data | [task2_regression](task2_regression/) | Not started |
| 3. MNIST classifier (OOP) | `task3_mnist` | Not started |

## Setup

Python 3.10 or newer is required. Run all commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

**Task 1.** Prints the number of islands on a map:

```bash
python task1_islands/islands.py task1_islands/examples/example_1.txt
```

## Tests

```bash
pytest
```
