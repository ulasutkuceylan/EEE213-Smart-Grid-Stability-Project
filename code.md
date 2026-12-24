---
layout: default
title: "Code, sources and reproducibility"
---

# Code, sources and reproducibility

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

## Reproduce
From the repository root:

```bash
python -m pip install -r requirements.txt
python run.py
python verify_outputs.py
```

To regenerate the site from existing saved results without retraining or modifying the plots:

```bash
python run.py --site-only
python verify_outputs.py --check-site
```

The regeneration command prints the additional report comparisons and independently recalculates the dummy training/test means, SSE, SST and R² from the included dataset. It does not retrain the complex models. The CSV is required; LF and CRLF line endings are normalized for the integrity check. The site check regenerates the pages in a temporary folder and compares them with the committed Markdown files. For a full reproduction test, run `python verify_outputs.py --reproduce` in a fresh clone with the required package versions. A saved-result check alone is not a fresh-clone reproduction test.

[Python source](run.py) · [Recorded console](console_output.txt) · [Results JSON](results.json)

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

## Software versions

| Quantity | Value |
|---|---:|
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| scipy | 1.17.0 |

The table above contains the package versions recorded in the original experiment; the original Python environment is documented in the [repository README](README.md). The [requirements file](requirements.txt) also pins plotting and thread-pool packages. Required dependency versions are listed below (configuration, not independent runtime measurements).

| Quantity | Value |
|---|---:|
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scipy | 1.17.0 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.8 |
| threadpoolctl | 3.6.0 |

## AI use
ChatGPT assisted with project planning, mathematical explanations, Python implementation, website preparation, interpretation of results, and post-presentation clarification of metric definitions and reporting. I executed the experiments on my own computer and checked the saved results using the verification script. I am responsible for understanding and defending the numerical and machine learning methods.
