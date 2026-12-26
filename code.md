---
layout: default
title: "Code, sources and reproducibility"
---

# Code, sources and reproducibility

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

## Reproduce
Choose the command sequence according to your purpose. The repository already contains the experiment outputs.

### Full experiment and verification

From the repository root, install the pinned packages, run the complete numerical and machine-learning experiment, and verify its saved results.

```bash
python -m pip install -r requirements.txt
python run.py
python verify_outputs.py
```

### Documentation-only regeneration (no training)

To rebuild the pages from existing saved results without retraining the models, use these commands. The two summary figures are regenerated from recorded results; other plots remain from the full experiment:

```bash
python run.py --site-only
python verify_outputs.py --check-site
```

The regeneration command prints the worked numerical values, model count, CV and test ranking, the benchmark-relative test R²_OS scores (also called MSE skill), additional report comparisons and independently recalculates the dummy training/test means, SSE, SST and R² from the included dataset. It does not retrain the complex models. The CSV is required; LF and CRLF line endings are normalized for the integrity check. The site check regenerates the pages in a temporary folder and compares them with the committed Markdown files. For a full reproduction test, run `python verify_outputs.py --reproduce` in a fresh clone with the required package versions. A saved-result check alone is not a fresh-clone reproduction test.

[Python source](run.py) · [Recorded console](console_output.txt) · [Results JSON](results.json) · [Verification script](verify_outputs.py)

## Dataset integrity verification

The verification script checks the CSV against the fingerprint recorded by the experiment. Windows and Git may store line endings differently (CRLF versus LF); normalization accounts for this without modifying numerical observations. A mismatch outside these canonical fingerprints stops the baseline audit.

<details>
<summary>Show technical SHA-256 fingerprints</summary>
<pre><code>Recorded experiment:
02bcd212dc31b6d1b9acbf8d7f7e722a50da917ae204ba34d9dbd3d824d2e255
Canonical LF:
02bcd212dc31b6d1b9acbf8d7f7e722a50da917ae204ba34d9dbd3d824d2e255
Canonical CRLF:
7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83
</code></pre>
</details>

## Evidence map

| Website claim or visual | Reproducible source |
|---|---|
| Numerical equations, first correction and Brent bracket | numerical() and numerical_evidence() in run.py; numerical inputs and worked_evidence in results.json |
| Numerical residual history and convergence plot | numerical.residual_history_pu and iteration_table in results.json; plot_summary_figures() |
| Dataset, split and EDA | ml() and dummy_r2_audit(); machine_learning.data and eda |
| Selected hyperparameters and CV error | model_specs() and GridSearchCV in ml(); machine_learning.models |
| Main MAE and R²_OS table and comparison figure | enrich_results() and plot_summary_figures(); per-model MAE_s^-1 and test_R2_OS_dimensionless |
| Conventional R², residual and sign metrics | ml(), mse_skill_score(), dummy_r2_audit(); machine_learning.models and baseline_reference_only |
| Learning curve, residual diagnostics and importance | ml(); learning_curve_diagnostics, residual_diagnostics and permutation_importance_s^-1 |

The primary test R²_OS is derived from each model's same-split RMSE and the fitted dummy RMSE. Conventional test R² is reported separately for the learned models, and the exact dummy result is disclosed in the baseline audit. Every value in the summary tables is generated from the experiment or the independent audit; no displayed R² is clipped. The verification script checks the saved numerical residuals, both score definitions, model rankings, diagnostic identities, exploratory statistics recomputed from the CSV, and regenerated pages.

## References

[1] V. Arzamasov, "Electrical Grid Stability Simulated Data," UCI Machine Learning Repository, 2018. [Online]. Available: <https://doi.org/10.24432/C5PG66>

[2] Creative Commons, "Attribution 4.0 International (CC BY 4.0)." [Online]. Available: <https://creativecommons.org/licenses/by/4.0/>

[3] Scikit-learn Developers, "Kernel ridge regression." [Online]. Available: <https://scikit-learn.org/stable/modules/kernel_ridge.html>

[4] Scikit-learn Developers, "ExtraTreesRegressor." [Online]. Available: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html>

[5] Scikit-learn Developers, "MLPRegressor." [Online]. Available: <https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html>

[6] C. G. Broyden, "A class of methods for solving nonlinear simultaneous equations," Mathematics of Computation, vol. 19, no. 92, pp. 577-593, 1965. doi: 10.1090/S0025-5718-1965-0198670-6.

[7] SciPy Developers, "scipy.optimize.brentq." [Online]. Available: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html>

[8] V. Arzamasov, K. Böhm, and P. Jochem, "Towards Concise Models of Grid Stability," 2018. [Online]. Available: <https://dbis.ipd.kit.edu/download/DSGC_simulations.pdf>

[9] Scikit-learn Developers, "r2_score," scikit-learn 1.8 documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.r2_score.html>

[10] Scikit-learn Developers, "HistGradientBoostingRegressor," scikit-learn documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html>

[11] Scikit-learn Developers, "GaussianProcessRegressor," scikit-learn documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html>

[12] Scikit-learn Developers, "Matern kernel," scikit-learn documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.gaussian_process.kernels.Matern.html>

[13] S. Hawinkel, W. Waegeman, and S. Maere, "Out-of-Sample R²: Estimation and Inference," The American Statistician, vol. 78, no. 1, pp. 15–25, 2024. doi: 10.1080/00031305.2023.2216252.

## Software versions

| Quantity | Value |
|---|---:|
| Python | 3.12.16 |
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| scipy | 1.17.0 |
| matplotlib | 3.10.8 |
| threadpoolctl | 3.6.0 |

The table above records the actual runtime versions of the expanded experiment. The earlier Windows experiment used a different Python interpreter version; the [repository README](README.md) explains both environments. The [requirements file](requirements.txt) also pins plotting and thread-pool packages. Required dependency versions are listed below (configuration, not independent runtime measurements).

| Quantity | Value |
|---|---:|
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scipy | 1.17.0 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.8 |
| threadpoolctl | 3.6.0 |

## AI use
ChatGPT (December 2026) assisted with project planning, mathematical explanations, Python implementation, website preparation, and interpretation. The original experiments were executed on my computer and checked using the verification script. After instructor feedback, ChatGPT helped select two additional model families, implemented their fixed CV grids, executed the expanded comparison in its Python environment, regenerated the tables and plots, and checked consistency. ChatGPT also clarified the benchmark-relative out-of-sample R² definition, linked the report tables and figures to the saved numerical results, improved the report layout and explained the EDA and worked equations. The readability revision regenerated the pages from saved results without changing predictions or the test split. Further review clarified the research questions, separated benchmark-relative and conventional R² comparisons, and strengthened the saved-output verification. I am responsible for reviewing the results, reproducing them in my own environment, and explaining the methods during the defence.
