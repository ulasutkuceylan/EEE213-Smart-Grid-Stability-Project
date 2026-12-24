---
layout: default
title: "Dataset and machine learning comparison"
---

# Dataset and machine learning comparison

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

<div class="jump-links"><strong>On this page</strong><a href="#data-and-task">Data and task</a><a href="#dataset-audit">Dataset audit</a><a href="#models-and-validation">Models and validation</a><a href="#selected-hyperparameters">Selected hyperparameters</a><a href="#unified-model-comparison">Unified model comparison</a><a href="#understanding-the-metrics">Understanding the metrics</a><a href="#mean-baseline">Mean baseline</a><a href="#learning-curve">Learning curve</a><a href="#quantitative-residual-analysis">Quantitative residual analysis</a><a href="#permutation-importance-for-the-cv-selected-model">Permutation importance</a></div>

## Data and task
Arzamasov, V. (2018). [Electrical Grid Stability Simulated Data](https://doi.org/10.24432/C5PG66). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data describe a simulated four-node grid, not field measurements.

**Engineering question:** Can a supervised regression model estimate the simulated grid's local stability margin from operating and control parameters? The dataset represents a star-shaped network with a central generator and peripheral loads under decentralized smart-grid control.

| Variable group | Physical meaning | Unit and treatment |
|---|---|---|
| tau1–tau4 | Participant reaction delays | s; input |
| p2–p4 | Normalized nominal consumer power; negative for consumption | s⁻²; input, not watts |
| g1–g4 | Control coefficients proportional to price elasticity | s⁻¹; input, not raw dimensionless elasticity |
| p1 | Generator power balances consumer power | s⁻²; excluded as redundant |
| stab | Maximum real part of characteristic roots used for local stability analysis | s⁻¹; continuous regression target |
| stabf | Stability category derived from stab | categorical; excluded to prevent target leakage |

The units are those of the underlying normalized delayed-control model, see [the companion study, Table II](https://dbis.ipd.kit.edu/download/DSGC_simulations.pdf), not direct SI measurements of electrical power.

**Target interpretation:** Negative stab indicates local asymptotic stability, positive stab indicates linear instability, and zero is the stability boundary. At exactly zero, linearized analysis alone does not establish asymptotic stability. The code uses the sign test stab > 0 to label instability. Regression predicts the continuous value, including its distance to the boundary, rather than only a binary category.

The original CSV is retained under its attribution licence; all preprocessing occurs in memory.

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
| Recorded experiment CSV SHA-256 (raw file bytes) | 7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83 |

The CSV in Git uses LF line endings, while the original Windows execution used CRLF line endings. The raw checksum recorded by an experiment can depend on its checkout environment. The two canonical byte-level checksums differ only by line endings, and the recorded checksum must match one of them before recomputing the baseline.

| Quantity | Value |
|---|---:|
| Canonical LF SHA-256 | 02bcd212dc31b6d1b9acbf8d7f7e722a50da917ae204ba34d9dbd3d824d2e255 |
| Canonical CRLF SHA-256 | 7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83 |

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
- **Kernel Ridge Regression (KRR):** learns a regularized weighted combination of similarities, with the radial basis function (RBF) kernel. Alpha controls regularization and gamma controls the kernel's response to distance. The kernel is applied to standardized inputs.
- **Extra Trees:** averages randomized regression trees; feature selection and randomly generated split thresholds introduce diversity. Its predictions are averages of the constituent tree predictions. The leaf-size setting limits leaf complexity.
- **Multilayer Perceptron (MLP):** a feedforward neural network with ReLU hidden activations, a linear regression output, Adam optimization, L2 regularization and early stopping. It learns nonlinear feature interactions.
- **Dummy mean:** predicts the training-target mean for every sample. It has no tuned settings and is a reference, not an additional trained nonlinear model.

KRR and MLP scale both input features and the target within each fit; predictions are inverse-transformed before scoring in the original target unit. Extra Trees uses a pipeline without scaling. The split is stratified by the target sign; the CV splitter is shuffled KFold (not stratified KFold). Each candidate uses the same training folds and mean absolute error. Hyperparameters are selected by the lowest mean CV MAE, never by test MAE. After the search, the best settings are refitted on the training data and the test predictions are evaluated. See [run.py](run.py) for complete search grids and fixed settings.

## EDA decisions and validation protocol

- No missing input values were found, so imputation was unnecessary.
- Identical feature-vector duplicates were checked before splitting.
- The redundant p1 feature was removed because power parameters sum to zero.
- The target-derived stabf feature was excluded to prevent leakage.
- Kernel Ridge and MLP use input and target scaling within the fitting procedure; Extra Trees uses a pipeline without scaling.
- A stratified random split uses the stability-label sign, with the seed and split counts reported in the data audit.
- The exploratory statistics summarize the full retained dataset descriptively; they are not fitted transformations or model selection scores. The same shuffled training-only KFold folds and MAE score apply to the dummy and all trained models. The displayed CV standard deviation describes fold-to-fold variability, not a confidence interval.
- The reported rerun retained the original split and search settings. Previously observed test outcomes were not used to change model choices. The test set is not a new independent holdout.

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

| Model | CV mean MAE ↓ (s⁻¹) | CV SD (s⁻¹) | Test MAE ↓ (s⁻¹) | Test RMSE ↓ (s⁻¹) | Test R² ↑ (dimensionless) |
|---|---:|---:|---:|---:|---:|
| Dummy mean | 0.0312247088 | 0.000378947893 | 0.0315071124 | 0.0373023864 | −0.0000389243 |
| Kernel Ridge Regression | 0.00493712508 | 5.17456239 × 10⁻⁵ | 0.00477509811 | 0.00742123332 | 0.9604181723 |
| Extra Trees Regression | 0.00831824372 | 0.000176992003 | 0.00802490307 | 0.010636806 | 0.9186858453 |
| **Multilayer Perceptron** | **0.00493407551** | 5.38996764 × 10⁻⁵ | **0.00471150385** | 0.00698872088 | 0.9648974179 |

This is the primary comparison table: every row uses the same split and CV folds. Down arrows mean lower is better; up arrows mean higher is better. Bold CV mean MAE identifies the chosen model. Exact unrounded results remain in [results.json](results.json).

**Important: Which definition of R² is used?** All three trained models have test R² between zero and one. The mean-only dummy is not a fourth competing ML method. Its test R² is slightly negative (approximately zero), because the held-out test mean differs from the training mean. With nonconstant evaluation targets, the general scikit-learn regression score has an upper bound of one but no finite lower bound. The detailed [independent dummy R² check](#mean-baseline) confirms the value from the original CSV. It is not an accuracy percentage.

## Understanding the metrics

Let y denote an actual target value, ŷ its predicted value, n the count of evaluated samples, and ȳ the mean of the actual values in that evaluation set.

| Metric | Definition | Interpretation |
|---|---|---|
| MAE (s⁻¹) | Σ abs(ŷ − y) / n | Average size of absolute prediction errors; lower is better. Primary selection metric. |
| RMSE (s⁻¹) | √(Σ(ŷ − y)² / n) | Penalizes larger errors more strongly; lower is better. |
| R² (dimensionless) | 1 − SSE/SST, where SSE = Σ(ŷ − y)² and SST = Σ(y − ȳ)² | Relative squared-error fit; higher is better. A perfect prediction gives 1; 0 matches the evaluation-set mean reference in squared error; a larger SSE than SST gives a negative value. Not classification accuracy. |
| CV mean MAE / SD (s⁻¹) | Mean and population standard deviation of the fold MAEs | Mean is the selection metric; SD indicates variability across folds. |
| Near-boundary MAE (s⁻¹) | MAE restricted to actual targets whose absolute value is within the stated threshold | Small errors near the stability boundary matter because they may reverse the predicted sign. |
| Balanced accuracy (dimensionless) | Average of stable-class recall and unstable-class recall | Sign-based secondary classification diagnostic, not the regression training objective. |
| False-stable count | Actual unstable (y > 0), predicted non-positive (ŷ ≤ 0) | An unsafe sign error; assess together with both class recalls. |
| Baseline improvement (%) | 100 × (1 − model test MAE / dummy test MAE) | Relative reduction in MAE, not percent accuracy. |

**When is the range 0–1 guaranteed?** For ordinary least squares with an intercept, evaluated on the same nonconstant training data used for fitting, the residual squared error cannot exceed the mean-only fit’s squared error; therefore the in-sample coefficient of determination lies between zero and one. This guarantee does not extend to arbitrary predictions on held-out data or arbitrary nonlinear models. Squared Pearson correlation also lies between zero and one when defined, but it is a different quantity and is undefined for constant dummy predictions. It is not substituted for predictive R² in this study.

For near-zero numerical values, scientific notation preserves the sign and exponent. For R², the tables show ordinary decimals to prevent exponent confusion. Values are rounded only for display; selection uses full precision.

See also the [R² metric documentation for the installed scikit-learn release](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.r2_score.html).

## Held-out and validation comparison

| Metric | Kernel Ridge Regression | Extra Trees Regression | Multilayer Perceptron |
|---|---:|---:|---:|
| Validation MAE (s⁻¹) | 0.00493712508 | 0.00831824372 | **0.00493407551** |
| Test MAE (s⁻¹) | 0.00477509811 | 0.00802490307 | **0.00471150385** |
| Test RMSE (s⁻¹) | 0.00742123332 | 0.010636806 | **0.00698872088** |
| Test R² (dimensionless) | 0.9604181723 | 0.9186858453 | **0.9648974179** |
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
| Test R² (dimensionless) | −0.0000389243 |
| Training MAE (s⁻¹) | 0.0312221443 |
| Near-boundary MAE (s⁻¹) | 0.0152833447 |
| Balanced accuracy (dimensionless) | 0.5 |
| False-stable predictions (count) | 0 |
| Unstable recall (dimensionless) | 1 |
| CV mean MAE (s⁻¹) | 0.0312247088 |
| CV MAE standard deviation (s⁻¹) | 0.000378947893 |

**Why is dummy test R² negative?** The value is **−0.0000389243** (−3.89242604 × 10⁻⁵), dimensionless. It is close to zero, not a missing value or a negative accuracy percentage. The dummy predicts the mean of the training targets, while R² uses the mean of the evaluated test targets in its denominator. For a constant prediction c, SSE = SST + n(c − test mean)²; therefore R² is slightly negative whenever these means differ. It is reported without clipping or changing the metric.

### Independent numerical check of R²
The following values are recomputed directly from the repository CSV using the original split and the mean-only dummy. No complex model is retrained and no test data is used for fitting.

| Quantity | Value |
|---|---:|
| Training mean (s⁻¹) | 0.0156843555055 |
| Test mean (s⁻¹) | 0.0159170779919 |
| Test SSE (s⁻²) | 2.78293605695 |
| Test SST (s⁻²) | 2.78282773744 |
| SSE/SST (dimensionless) | 1.0000389243 |
| Dummy **training** R² (dimensionless) | 0 |
| Dummy **test** R² (dimensionless) | −0.0000389243 |

Because the training and test means differ, test SSE exceeds test SST. The dummy has zero R² on training data and a slightly negative R² on the held-out test data. Both are mathematically valid. Run `python run.py --site-only` to print this check, or `python verify_outputs.py --check-site` to check the generated pages.

Under the sign rule, the dummy predicts every test case as unstable. Its zero false-stable count and perfect unstable recall are misleading in isolation: it fails to distinguish the stable class. Its balanced accuracy is at the chance reference level.

## Evidence-based comparison
Selected by training-only CV: **Multilayer Perceptron**. Lowest observed test MAE: **Multilayer Perceptron**. A different test winner is possible; do not retune using the test set.

- **Validation MAE (s⁻¹):** Multilayer Perceptron — 0.00493407551 (best observed among trained models).
- **Test MAE (s⁻¹):** Multilayer Perceptron — 0.00471150385 (best observed among trained models).
- **Test RMSE (s⁻¹):** Multilayer Perceptron — 0.00698872088 (best observed among trained models).
- **Test R² (dimensionless):** Multilayer Perceptron — 0.9648974179 (best observed among trained models).
- **CV MAE standard deviation (s⁻¹):** Kernel Ridge Regression — 5.17456239 × 10⁻⁵ (best observed among trained models).
- **Near-boundary MAE (s⁻¹):** Kernel Ridge Regression — 0.00332949127 (best observed among trained models).
- **False-stable predictions (count):** Multilayer Perceptron — 21 (best observed among trained models).
- **Balanced accuracy (dimensionless):** Multilayer Perceptron — 0.975887182 (best observed among trained models).
- **Improvement over baseline (%):** Multilayer Perceptron — 85.0462213 (best observed among trained models).

**Selection strength:** KRR minus MLP mean CV MAE = 3.04957045 × 10⁻⁶ s⁻¹; KRR minus MLP test MAE = 6.35942529 × 10⁻⁵ s⁻¹. The CV difference is smaller than either model's reported fold SD. MLP is the observed winner by the preselected metric, but this is not evidence of a statistically significant or universal advantage over KRR.

The smaller KRR training-to-test MAE gap and better near-boundary MAE are important trade-offs. Extra Trees has almost zero training error but a much larger test error, consistent with a larger generalization gap. Nonlinear feature interactions, smoothness, scaling and regularization are plausible explanations, not demonstrated causal effects.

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

The learning curve uses the CV-selected model with fixed hyperparameters and training-only folds. The band represents one fold standard deviation either side of the mean, not a confidence interval. Validation MAE decreases and the training-validation gap narrows overall, suggesting a variance limitation and possible benefit from more data. The learning-curve score can differ slightly from grid-search CV because learning_curve shuffles the order of the training observations.

## Quantitative residual analysis

![residuals](figures/residuals.png)

*Figure: The prediction error distributions illustrate model differences; Multilayer Perceptron has the lowest overall RMSE.*



Prediction error (residual) is defined as predicted minus actual stability. Positive values are overpredictions; negative values are underpredictions. A small mean error and weak linear correlation with predictions do not establish that individual errors are small, homoscedastic, independent or normally distributed.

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

*Figure: For the selected model, shuffling reaction times and elasticity-related coefficients increases test MAE more than shuffling nominal power features; this is predictive importance, not causation.*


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

Importance is the mean change in test MAE after shuffling one feature while holding the fitted model fixed. Larger positive values suggest greater predictive dependence. A small negative value, such as p4, means shuffling slightly reduced measured error in this finite sample; it does not prove that the feature has a negative physical effect or is harmful. Correlated or redundant inputs can also affect the estimates. No causal interpretation is justified.

## Discussion and conclusion

The Multilayer Perceptron achieved the best overall predictive performance in the reported experiment according to mean cross-validation MAE and held-out test MAE. It also achieved the lowest RMSE, highest R², and highest balanced accuracy among the three trained models. However, Kernel Ridge Regression provided better near-boundary accuracy, a smaller generalization gap, and slightly lower cross-validation variability. Extra Trees showed a substantially larger generalization gap. Nonlinear feature interactions may explain the strong MLP performance, although statistical significance and causal superiority have not been established. The simulated data cover a limited network configuration and assumed control parameters. The chosen model is not validated for operational grid decisions.
