# EEE213 Smart Grid Stability Prediction and Nonlinear Numerical Analysis

The project compares Newton–Raphson and Broyden for a separate nonlinear AC power-flow problem, and five regressors for the UCI Electrical Grid Stability Simulated Data: Kernel Ridge, Extra Trees, Multilayer Perceptron, Histogram Gradient Boosting, and Gaussian Process Regression with Matérn covariance. The mean-only dummy is a reference, not a sixth fitted method.

The original comparison ran on Windows with Python 3.13.1. After instructor feedback the expanded comparison was executed in a Python 3.12 environment with the same pinned package versions. The exact runtime version is recorded in results.json. The original split and original three model grids are retained; the expanded study reuses the previously observed test set, not a new independent holdout.

## Reproduction

Install the pinned dependencies and run from the repository root:

```bash
python -m pip install -r requirements.txt
python run.py
python verify_outputs.py
python verify_outputs.py --check-site
```

For a clean rerun that compares saved metrics:

```bash
python verify_outputs.py --reproduce
```

Exact Kernel Ridge and Gaussian Process use dense kernel matrices and may be memory intensive. The experiment caps numerical-library threads; the run can take several minutes. Small numerical or optimization differences across platforms may occur. The numerical study does not reproduce the dataset's dynamic simulator. There is no separate Gradient Descent numerical experiment.

## Regenerate the report and summary figures

Run `python run.py --site-only` to regenerate the Markdown pages and the convergence and MAE/R²_OS comparison figures from recorded numerical results, and print the benchmark-relative test R²_OS values (dummy = 0) and the independent conventional dummy R² audit without retraining from scratch. GitHub Pages builds from `main`, repository root; the public page addresses are unchanged. The original presentation video is retained and explicitly labelled as predating the five-model extension.

The unified table reports benchmark-relative test R²_OS; conventional R² is reported separately for learned models and the exact dummy value in the baseline audit. Both are shown without clipping; the dummy has R²_OS = 0 by definition, but its conventional test R² is slightly negative. No metrics, split, or predictions have been altered.

The results JSON includes the exact benchmark-relative test R²_OS for every predictor, the conventional scikit-learn R² separately, and worked numerical evidence. The original input CSV, fixed training/test split and trained-model metrics are retained. The evidence map in code.md identifies the code path for each table and figure.
