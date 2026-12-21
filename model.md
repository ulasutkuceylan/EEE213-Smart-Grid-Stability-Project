---
layout: default
title: "Dataset and machine learning comparison"
---

# Dataset and machine learning comparison

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

<div class="jump-links"><strong>On this page</strong><a href="#data-and-task">Data and task</a><a href="#dataset-audit">Dataset audit</a><a href="#models-and-validation">Models and validation</a><a href="#selected-hyperparameters">Selected hyperparameters</a><a href="#unified-model-comparison">Unified model comparison</a><a href="#learning-curve">Learning curve</a><a href="#quantitative-residual-analysis">Quantitative residual analysis</a><a href="#permutation-importance-for-the-cv-selected-model">Permutation importance</a></div>

## Data and task
Arzamasov, V. (2018). [Electrical Grid Stability Simulated Data](https://doi.org/10.24432/C5PG66). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data describe a simulated four-node grid, not field measurements.

Predict `stab`, the maximum real part of a characteristic root (s⁻¹). Positive values indicate linear instability. Exclude `stabf` (target leakage) and `p1` (redundancy). Reaction times are in s, normalized power parameters in s⁻², and elasticity coefficients in s⁻¹.

## Dataset audit

| Quantity | Value |
|---|---:|
| Dataset rows (count) | 10,000 |
| Dataset columns (count) | 14 |
| Duplicate rows (count) | 0 |
| Removed feature duplicates (count) | 0 |
| Missing cells (count) | 0 |
| Input features (count) | 11 |
| Input variables | tau1, tau2, tau3, tau4, p2, p3, p4, g1, g2, g3, g4 |
| Training samples (count) | 8,000 |
| Test samples (count) | 2,000 |
| Near-boundary test samples (count) | 273 |
| Near-boundary threshold (s⁻¹) | 0.01 |
| Random seed (dimensionless) | 42 |
| Cross-validation folds (count) | 5 |
| Dataset SHA-256 checksum | 7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83 |

## Exploratory statistics

| Variable | Unit | Min | Max | Mean | Pearson r (dimensionless) |
|---|---|---:|---:|---:|---:|
| tau1 | s | 0.500793021 | 9.99946947 | 5.24999993 | 0.275760762 |
| tau2 | s | 0.50014136 | 9.99983656 | 5.25000102 | 0.290975398 |
| tau3 | s | 0.500788153 | 9.99945001 | 5.25000352 | 0.280699554 |
| tau4 | s | 0.500472961 | 9.9994433 | 5.24999706 | 0.278575951 |
| p2 | s⁻² | −1.99989096 | −0.500108276 | −1.25000046 | 0.00625536303 |
| p3 | s⁻² | −1.99994467 | −0.500072252 | −1.24999974 | −0.00332095361 |
| p4 | s⁻² | −1.99992633 | −0.500024529 | −1.24999976 | −0.0207860006 |
| g1 | s⁻¹ | 0.0500093036 | 0.999937073 | 0.524999789 | 0.282774115 |
| g2 | s⁻¹ | 0.050053101 | 0.999944294 | 0.525000258 | 0.293600975 |
| g3 | s⁻¹ | 0.0500536924 | 0.999981832 | 0.52500034 | 0.308235315 |
| g4 | s⁻¹ | 0.050028494 | 0.999930048 | 0.525000091 | 0.279214266 |
| stab | s⁻¹ | −0.0807598924 | 0.109403206 | 0.0157309 | 1 |

## Models and validation
Kernel Ridge uses an RBF kernel and L2 regularization. Extra Trees averages randomized regression trees. MLP uses nonlinear hidden layers and early stopping. The KRR and MLP pipelines scale the input and target within the fitting procedure. Grid search uses only the training split. Select the model by lowest mean cross-validation MAE, then audit held-out performance. The training-mean baseline is a reference, not a fourth tuned model.

## EDA decisions and validation protocol

- No missing input values were found, so imputation was unnecessary.
- Identical feature-vector duplicates were checked before splitting.
- The redundant p1 feature was removed because power parameters sum to zero.
- The target-derived stabf feature was excluded to prevent leakage.
- Kernel Ridge and MLP use input and target scaling within the fitting procedure; Extra Trees uses a pipeline without scaling.
- A stratified random split uses the stability-label sign, with the seed and split counts reported in the data audit.
- The same shuffled training-only cross-validation folds and MAE score apply to the dummy and all trained models.
- This rerun retains the original split and search settings. Previously observed test outcomes were not used to change model choices. The test set is not a new independent holdout.

## Selected hyperparameters

### Kernel Ridge Regression

| Quantity | Value |
|---|---:|
| Hyperparameter candidates (count) | 4 |
| Regularization α (dimensionless) | 0.1 |
| RBF kernel γ (dimensionless) | 0.1 |

### Extra Trees Regression

| Quantity | Value |
|---|---:|
| Hyperparameter candidates (count) | 4 |
| Maximum feature fraction (dimensionless) | 1 |
| Minimum leaf samples (count) | 1 |

### Multilayer Perceptron

| Quantity | Value |
|---|---:|
| Hyperparameter candidates (count) | 4 |
| Regularization α (dimensionless) | 0.0001 |
| Hidden-layer neurons (counts) | 128, 64 |

## Unified model comparison

| Model | CV mean MAE (s⁻¹) | CV SD (s⁻¹) | Test MAE (s⁻¹) |
|---|---:|---:|---:|
| Dummy mean | 0.0312247088 | 0.000378947893 | 0.0315071124 |
| Kernel Ridge Regression | 0.00493712508 | 5.17456239 × 10⁻⁵ | 0.00477509811 |
| Extra Trees Regression | 0.00831824372 | 0.000176992003 | 0.00802490307 |
| **Multilayer Perceptron** | **0.00493407551** | 5.38996764 × 10⁻⁵ | **0.00471150385** |

## Held-out and validation comparison

| Metric | Kernel Ridge Regression | Extra Trees Regression | Multilayer Perceptron |
|---|---:|---:|---:|
| Validation MAE (s⁻¹) | 0.00493712508 | 0.00831824372 | **0.00493407551** |
| Test MAE (s⁻¹) | 0.00477509811 | 0.00802490307 | **0.00471150385** |
| Test RMSE (s⁻¹) | 0.00742123332 | 0.010636806 | **0.00698872088** |
| Test R² (dimensionless) | 0.960418172 | 0.918685845 | **0.964897418** |
| CV MAE standard deviation (s⁻¹) | **5.17456239 × 10⁻⁵** | 0.000176992003 | 5.38996764 × 10⁻⁵ |
| Near-boundary MAE (s⁻¹) | **0.00332949127** | 0.00606078674 | 0.00372254441 |
| False-stable predictions (count) | 25 | 32 | **21** |
| Balanced accuracy (dimensionless) | 0.971557353 | 0.938427666 | **0.975887182** |
| Training MAE (s⁻¹) | 0.0031303825 | 4.23923201 × 10⁻¹⁴ | 0.00288379634 |
| Test minus training MAE (s⁻¹) | 0.00164471561 | 0.00802490307 | 0.00182770751 |
| Improvement over baseline (%) | 84.8443804 | 74.5298682 | **85.0462213** |

Bold entries mark the best observed value among trained models for metrics with a preferred direction.

## Mean baseline

| Quantity | Value |
|---|---:|
| Test MAE (s⁻¹) | 0.0315071124 |
| Test RMSE (s⁻¹) | 0.0373023864 |
| Test R² (dimensionless) | −3.89242604 × 10⁻⁵ |
| Training MAE (s⁻¹) | 0.0312221443 |
| Near-boundary MAE (s⁻¹) | 0.0152833447 |
| Balanced accuracy (dimensionless) | 0.5 |
| False-stable predictions (count) | 0 |
| Unstable recall (dimensionless) | 1 |
| CV mean MAE (s⁻¹) | 0.0312247088 |
| CV MAE standard deviation (s⁻¹) | 0.000378947893 |

## Evidence-based comparison
Selected by training-only CV: **Multilayer Perceptron**. Lowest observed test MAE: **Multilayer Perceptron**. A different test winner is possible; do not retune using the test set.

- **Validation MAE (s⁻¹):** Multilayer Perceptron — 0.00493407551 (best observed).
- **Test MAE (s⁻¹):** Multilayer Perceptron — 0.00471150385 (best observed).
- **Test RMSE (s⁻¹):** Multilayer Perceptron — 0.00698872088 (best observed).
- **Test R² (dimensionless):** Multilayer Perceptron — 0.964897418 (best observed).
- **CV MAE standard deviation (s⁻¹):** Kernel Ridge Regression — 5.17456239 × 10⁻⁵ (best observed).
- **Near-boundary MAE (s⁻¹):** Kernel Ridge Regression — 0.00332949127 (best observed).
- **False-stable predictions (count):** Multilayer Perceptron — 21 (best observed).
- **Balanced accuracy (dimensionless):** Multilayer Perceptron — 0.975887182 (best observed).
- **Improvement over baseline (%):** Multilayer Perceptron — 85.0462213 (best observed).

A smaller error gap can indicate less overfitting, but must be considered alongside absolute errors. The comparisons do not establish causal reasons for superiority; investigate smoothness, regularization and feature interactions as hypotheses.

![mae](figures/mae.png)

*Figure: Multilayer Perceptron achieves the lowest held-out mean absolute error, followed closely by Kernel Ridge Regression.*


![predictions](figures/predictions.png)

*Figure: Multilayer Perceptron provides the closest overall agreement with actual stability values, consistent with its lowest RMSE.*


## Learning curve

![Learning curve](figures/learning_curve.png)

*Figure: Validation error decreases and the training-validation gap narrows as the training sample increases, suggesting a variance limitation.*


| Training count | Training MAE (s⁻¹) | Validation MAE (s⁻¹) | Validation SD (s⁻¹) | Gap (s⁻¹) |
|---:|---:|---:|---:|---:|
| 1,280 | 0.0027375395 | 0.00795287961 | 0.000112017041 | 0.00521534011 |
| 2,560 | 0.0031979073 | 0.00639491685 | 0.000265098562 | 0.00319700955 |
| 3,840 | 0.00313620831 | 0.00577320549 | 0.000117294537 | 0.00263699718 |
| 5,120 | 0.00348630977 | 0.0053198352 | 0.000135231177 | 0.00183352543 |
| 6,400 | 0.00316157972 | 0.00500056959 | 0.0001690664 | 0.00183898987 |

The learning curve uses the CV-selected model with fixed hyperparameters and training-only folds. The training-validation gap and validation-error trend help diagnose variance and potential benefits of more data.

## Quantitative residual analysis

![residuals](figures/residuals.png)

*Figure: The prediction error distributions illustrate model differences; Multilayer Perceptron has the lowest overall RMSE.*



Prediction error is defined as predicted minus actual stability.

| Quantity | Value |
|---|---:|
| Mean prediction error (s⁻¹) | 0.000251691754 |
| Median prediction error (s⁻¹) | −0.000123634433 |
| Prediction error standard deviation (s⁻¹) | 0.0069841872 |
| 5th percentile (s⁻¹) | −0.00968632826 |
| 95th percentile (s⁻¹) | 0.0110746133 |
| Correlation with predictions (dimensionless) | −0.0223321965 |

![Residual analysis](figures/residual_analysis.png)

*Figure: The selected model has a small mean prediction error and little linear association between residuals and predicted values.*


## Permutation importance for the CV-selected model

![importance](figures/importance.png)

*Figure: Reaction times and elasticity coefficients contribute more to prediction performance than the nominal power features.*


| Quantity | MAE increase (s⁻¹) |
|---|---:|
| tau4 | 0.0114541381 |
| tau3 | 0.0111731421 |
| tau1 | 0.0110973738 |
| tau2 | 0.0105702333 |
| g3 | 0.010203717 |
| g2 | 0.0101879435 |
| g1 | 0.0101787321 |
| g4 | 0.0101035445 |
| p2 | 6.72981224 × 10⁻⁵ |
| p3 | 3.22115806 × 10⁻⁵ |
| p4 | −4.53233792 × 10⁻⁵ |

Importance is measured as the increase in MAE (s⁻¹), not causal influence.

## Discussion and conclusion

The Multilayer Perceptron achieved the best overall predictive performance in the reported experiment according to mean cross-validation MAE and held-out test MAE. It also achieved the lowest RMSE, highest R2, and highest balanced accuracy among the three trained models. However, Kernel Ridge Regression provided better near-boundary accuracy, a smaller generalization gap, and slightly lower cross-validation variability. Extra Trees showed a substantially larger generalization gap. Nonlinear feature interactions may explain the strong MLP performance, although statistical significance and causal superiority have not been established.
