# Task 2. Regression on tabular data

The task is to predict `target` from 53 anonymized features. The metric is RMSE.

## Results

Only two features matter, and the target is an exact function of them.

```
target = x6² + x7
```

Correlation does not help here, the highest value is only about 0.01. I found `6` with mutual
information and a scatter plot. Then I subtracted `x6²` from the target and found `7` in the residuals.
All the steps and plots are in [eda.ipynb](eda.ipynb).

| Model | CV RMSE |
| --- | --- |
| Mean of the target (baseline) | 28.9 |
| Linear regression, all 53 features | 28.9 |
| Gradient boosting, `x6` only | 0.289 |
| Gradient boosting, all 53 features | 0.017 |
| Gradient boosting, `x6` and `x7` | 0.0098 |
| **Linear regression, `x6`, `x6²` and `x7` (final)** | **5e-13** |

On the hold-out set the final model gets 4e-14 and the baseline gets 29.0. Errors this
small are just float rounding, so the numbers can differ a bit on another machine.

## Validation

I keep 20% of the train data as a hold-out set and use it once, for the final check. On the other 80%
I compare the models with 5-fold CV. After that `train.py` fits the final model on all 90,000 rows.

An RMSE this low usually means data leakage. I do not think it is the case here, because `6` and `7`
are regular input features and the test file has them too. Most likely the dataset is synthetic and has
no noise. There is no target in the test file, so I cannot compute the RMSE there, but both features
have the same ranges in both files.

## Model

The final model is a linear regression on `x6`, `x6²` and `x7`. I do not hardcode the formula, the
model learns the coefficients from the data. It gets 1 for `x6²` and `x7`, and 0 for `x6` and the
intercept.

`x6²` is the only preprocessing step. The data has no NaNs or outliers, both features are numeric, and
scaling makes no practical difference for these models.

## How to run

Install the dependencies from the [main README](../README.md#setup) and run everything from the
repository root. The data is not in the repository, so first copy the files to these paths.

```
task2_regression/data/train.csv
task2_regression/data/hidden_test.csv
```

Train the model and make predictions.

```bash
python task2_regression/train.py      # prints the metrics and saves model.joblib
python task2_regression/predict.py    # saves predictions.csv
```

The trained model is already in the repository, so `predict.py` works without training. Use `--help` to
see how to change the paths.

`predictions.csv` has one `target` column with 10,000 rows in the same order as `hidden_test.csv`. The
task does not specify the format, so I used the column name from `train.csv`.

The notebook already has its outputs. If you want to run it again, use this command.

```bash
python -m nbconvert --to notebook --execute --inplace task2_regression/eda.ipynb
```

## Tests

```bash
python -m pytest task2_regression
```

The tests use generated data, so you do not need the CSV files.

## Files

| File | Description |
| --- | --- |
| `eda.ipynb` | EDA, model comparison and conclusions |
| `regression.py` | Data loading and model definition |
| `train.py` | Validation and training |
| `predict.py` | Inference |
| `predictions.csv` | Predictions for `hidden_test.csv` |
| `model.joblib` | Trained model |
| `test_regression.py` | Tests |
