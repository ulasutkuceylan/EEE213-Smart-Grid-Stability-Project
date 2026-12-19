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

[Python source](run.py) · [Recorded console](console_output.txt) · [Results JSON](results.json)

## Sources
- [UCI dataset and attribution](https://doi.org/10.24432/C5PG66), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Kernel Ridge](https://scikit-learn.org/stable/modules/kernel_ridge.html), [Extra Trees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html), [MLP](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html).
- [Broyden's original paper](https://doi.org/10.1090/S0025-5718-1965-0198670-6), [Brent solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html).

## AI use
ChatGPT assisted with project planning, mathematical explanations, Python implementation, website preparation, and interpretation of results. I executed the experiments on my own computer and checked the saved results using the verification script. I am responsible for understanding and defending the numerical and machine learning methods.

## Software versions
| Quantity | Value |
|---|---|
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| scipy | 1.17.0 |

