---
layout: default
title: "Dataset and machine learning comparison"
---

# Dataset and machine learning comparison

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

## Data and task
Arzamasov, V. (2018). [Electrical Grid Stability Simulated Data](https://doi.org/10.24432/C5PG66). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data describe a simulated four-node grid, not field measurements.

Predict `stab`, the maximum real part of a characteristic root (s⁻¹). Positive values indicate linear instability. Exclude `stabf` (target leakage) and `p1` (redundancy). Reaction times are in s, normalized power parameters in s⁻², and elasticity coefficients in s⁻¹.

## Models and validation
Kernel Ridge uses an RBF kernel and L2 regularization. Extra Trees averages randomized regression trees. MLP uses nonlinear hidden layers and early stopping. The KRR and MLP pipelines scale the input and target within the fitting procedure. Grid search uses only the training split. Select the model by lowest mean cross-validation MAE, then audit held-out performance. The training-mean baseline is a reference, not a fourth tuned model.

## Dataset audit
| Quantity | Value |
|---|---|
| raw_rows_count | 10000 |
| raw_columns_count | 14 |
| duplicate_rows_count | 0 |
| removed_feature_duplicates_count | 0 |
| missing_cells_count | 0 |
| feature_count | 11 |
| features | `["tau1", "tau2", "tau3", "tau4", "p2", "p3", "p4", "g1", "g2", "g3", "g4"]` |
| train_count | 8000 |
| test_count | 2000 |
| near_boundary_count | 273 |
| near_boundary_threshold_s^-1 | 0.01 |
| seed_dimensionless | 42 |
| folds_count | 5 |
| sha256 | 7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83 |

## Exploratory statistics
| Variable | Unit | Min | Max | Mean | Pearson r (dimensionless) |
|---|---|---:|---:|---:|---:|
| tau1 | s | 0.500793021 | 9.99946947 | 5.24999993 | 0.275760762 |
| tau2 | s | 0.50014136 | 9.99983656 | 5.25000102 | 0.290975398 |
| tau3 | s | 0.500788153 | 9.99945001 | 5.25000352 | 0.280699554 |
| tau4 | s | 0.500472961 | 9.9994433 | 5.24999706 | 0.278575951 |
| p2 | s⁻² | -1.99989096 | -0.500108276 | -1.25000046 | 0.00625536303 |
| p3 | s⁻² | -1.99994467 | -0.500072252 | -1.24999974 | -0.00332095361 |
| p4 | s⁻² | -1.99992633 | -0.500024529 | -1.24999976 | -0.0207860006 |
| g1 | s⁻¹ | 0.0500093036 | 0.999937073 | 0.524999789 | 0.282774115 |
| g2 | s⁻¹ | 0.050053101 | 0.999944294 | 0.525000258 | 0.293600975 |
| g3 | s⁻¹ | 0.0500536924 | 0.999981832 | 0.52500034 | 0.308235315 |
| g4 | s⁻¹ | 0.050028494 | 0.999930048 | 0.525000091 | 0.279214266 |
| stab | s⁻¹ | -0.0807598924 | 0.109403206 | 0.0157309 | 1 |

## Held-out and validation comparison
| Metric | Kernel Ridge Regression | Extra Trees Regression | Multilayer Perceptron |
|---|---:|---:|---:|
| Validation MAE (s⁻¹) | 0.00493712508 | 0.00831824372 | 0.00493407551 |
| Test MAE (s⁻¹) | 0.00477509811 | 0.00802490307 | 0.00471150385 |
| Test RMSE (s⁻¹) | 0.00742123332 | 0.010636806 | 0.00698872088 |
| Test R² (dimensionless) | 0.960418172 | 0.918685845 | 0.964897418 |
| CV MAE standard deviation (s⁻¹) | 5.17456239e-05 | 0.000176992003 | 5.38996764e-05 |
| Near-boundary MAE (s⁻¹) | 0.00332949127 | 0.00606078674 | 0.00372254441 |
| False-stable predictions (count) | 25 | 32 | 21 |
| Balanced accuracy (dimensionless) | 0.971557353 | 0.938427666 | 0.975887182 |
| Training MAE (s⁻¹) | 0.0031303825 | 4.23923201e-14 | 0.00288379634 |
| Test minus training MAE (s⁻¹) | 0.00164471561 | 0.00802490307 | 0.00182770751 |
| Improvement over baseline (%) | 84.8443804 | 74.5298682 | 85.0462213 |

## Selected hyperparameters

### Kernel Ridge Regression
| Quantity | Value |
|---|---|
| candidate_count | 4 |
| best_parameters | `{"regressor__kernelridge__alpha": 0.1, "regressor__kernelridge__gamma": 0.1}` |

### Extra Trees Regression
| Quantity | Value |
|---|---|
| candidate_count | 4 |
| best_parameters | `{"extratreesregressor__max_features": 1.0, "extratreesregressor__min_samples_leaf": 1}` |

### Multilayer Perceptron
| Quantity | Value |
|---|---|
| candidate_count | 4 |
| best_parameters | `{"regressor__mlpregressor__alpha": 0.0001, "regressor__mlpregressor__hidden_layer_sizes": [128, 64]}` |

## Mean baseline
| Quantity | Value |
|---|---|
| MAE_s^-1 | 0.0315071124 |
| RMSE_s^-1 | 0.0373023864 |
| R2_dimensionless | -3.89242604e-05 |
| train_MAE_s^-1 | 0.0312221443 |
| near_boundary_MAE_s^-1 | 0.0152833447 |
| balanced_accuracy_dimensionless | 0.5 |
| false_stable_count | 0 |
| unstable_recall_dimensionless | 1 |
| CV_MAE_s^-1 | 0.0312247088 |
| CV_MAE_std_s^-1 | 0.000378947893 |

## Evidence-based comparison
Selected by training-only CV: **Multilayer Perceptron**. Lowest observed test MAE: **Multilayer Perceptron**. A different test winner is possible; do not retune using the test set.

- Validation MAE (s⁻¹): best observed Multilayer Perceptron, 0.00493407551. Kernel Ridge Regression: 0.00493712508; Extra Trees Regression: 0.00831824372; Multilayer Perceptron: 0.00493407551.
- Test MAE (s⁻¹): best observed Multilayer Perceptron, 0.00471150385. Kernel Ridge Regression: 0.00477509811; Extra Trees Regression: 0.00802490307; Multilayer Perceptron: 0.00471150385.
- Test RMSE (s⁻¹): best observed Multilayer Perceptron, 0.00698872088. Kernel Ridge Regression: 0.00742123332; Extra Trees Regression: 0.010636806; Multilayer Perceptron: 0.00698872088.
- Test R² (dimensionless): best observed Multilayer Perceptron, 0.964897418. Kernel Ridge Regression: 0.960418172; Extra Trees Regression: 0.918685845; Multilayer Perceptron: 0.964897418.
- CV MAE standard deviation (s⁻¹): best observed Kernel Ridge Regression, 5.17456239e-05. Kernel Ridge Regression: 5.17456239e-05; Extra Trees Regression: 0.000176992003; Multilayer Perceptron: 5.38996764e-05.
- Near-boundary MAE (s⁻¹): best observed Kernel Ridge Regression, 0.00332949127. Kernel Ridge Regression: 0.00332949127; Extra Trees Regression: 0.00606078674; Multilayer Perceptron: 0.00372254441.
- False-stable predictions (count): best observed Multilayer Perceptron, 21. Kernel Ridge Regression: 25; Extra Trees Regression: 32; Multilayer Perceptron: 21.
- Balanced accuracy (dimensionless): best observed Multilayer Perceptron, 0.975887182. Kernel Ridge Regression: 0.971557353; Extra Trees Regression: 0.938427666; Multilayer Perceptron: 0.975887182.
- Improvement over baseline (%): best observed Multilayer Perceptron, 85.0462213. Kernel Ridge Regression: 84.8443804; Extra Trees Regression: 74.5298682; Multilayer Perceptron: 85.0462213.

A smaller error gap can indicate less overfitting, but must be considered alongside absolute errors. The comparisons do not establish causal reasons for superiority; investigate smoothness, regularization and feature interactions as hypotheses.

![mae](figures/mae.png)

*Figure: Multilayer Perceptron achieves the lowest held-out mean absolute error, followed closely by Kernel Ridge Regression.*


![predictions](figures/predictions.png)

*Figure: Multilayer Perceptron provides the closest overall agreement with actual stability values, consistent with its lowest RMSE.*


![residuals](figures/residuals.png)

*Figure: The prediction error distributions illustrate model differences; Multilayer Perceptron has the lowest overall RMSE.*


![importance](figures/importance.png)

*Figure: Reaction times and elasticity coefficients contribute more to prediction performance than the nominal power features.*


## Permutation importance for the CV-selected model
| Quantity | Value |
|---|---|
| tau4 | 0.0114541381 |
| tau3 | 0.0111731421 |
| tau1 | 0.0110973738 |
| tau2 | 0.0105702333 |
| g3 | 0.010203717 |
| g2 | 0.0101879435 |
| g1 | 0.0101787321 |
| g4 | 0.0101035445 |
| p2 | 6.72981224e-05 |
| p3 | 3.22115806e-05 |
| p4 | -4.53233792e-05 |

Importance is measured as the increase in MAE (s⁻¹), not causal influence.
## Discussion and conclusion

The Multilayer Perceptron achieved the best overall predictive performance in the reported experiment according to mean cross-validation MAE and held-out test MAE. It also achieved the lowest RMSE, highest R2, and highest balanced accuracy among the three trained models. However, Kernel Ridge Regression provided better near-boundary accuracy, a smaller generalization gap, and slightly lower cross-validation variability. Extra Trees showed a substantially larger generalization gap. Nonlinear feature interactions may explain the strong MLP performance, although statistical significance and causal superiority have not been established.


## EDA decisions and validation protocol

- No missing input values were found, so imputation was unnecessary.
- Identical feature-vector duplicates were checked before splitting.
- The redundant p1 feature was removed because power parameters sum to zero.
- The target-derived stabf feature was excluded to prevent leakage.
- Kernel Ridge and MLP use input and target scaling within the fitting procedure; Extra Trees uses a pipeline without scaling.
- A stratified random split uses the stability-label sign, with the seed and split counts reported in the data audit.
- The same shuffled training-only cross-validation folds and MAE score apply to the dummy and all trained models.
- This rerun retains the original split and search settings. Previously observed test outcomes were not used to change model choices. The test set is not a new independent holdout.

## Unified model comparison
| Model | CV mean MAE (s^-1) | CV SD (s^-1) | Test MAE (s^-1) |
|---|---:|---:|---:|
| Dummy mean | 0.0312247088 | 0.000378947893 | 0.0315071124 |
| Kernel Ridge Regression | 0.00493712508 | 5.17456239e-05 | 0.00477509811 |
| Extra Trees Regression | 0.00831824372 | 0.000176992003 | 0.00802490307 |
| Multilayer Perceptron | 0.00493407551 | 5.38996764e-05 | 0.00471150385 |

## Learning curve

![Learning curve](figures/learning_curve.png)

*Figure: Validation error decreases and the training-validation gap narrows as the training sample increases, suggesting a variance limitation.*


| Training count | Training MAE (s^-1) | Validation MAE (s^-1) | Validation SD (s^-1) | Gap (s^-1) |
|---:|---:|---:|---:|---:|
| 1280 | 0.0027375395 | 0.00795287961 | 0.000112017041 | 0.00521534011 |
| 2560 | 0.0031979073 | 0.00639491685 | 0.000265098562 | 0.00319700955 |
| 3840 | 0.00313620831 | 0.00577320549 | 0.000117294537 | 0.00263699718 |
| 5120 | 0.00348630977 | 0.0053198352 | 0.000135231177 | 0.00183352543 |
| 6400 | 0.00316157972 | 0.00500056959 | 0.0001690664 | 0.00183898987 |

The learning curve uses the CV-selected model with fixed hyperparameters and training-only folds. The training-validation gap and validation-error trend help diagnose variance and potential benefits of more data.

## Quantitative residual analysis

Prediction error is defined as predicted minus actual stability.

| Quantity | Value |
|---|---|
| mean_error_s^-1 | 0.000251691754 |
| median_error_s^-1 | -0.000123634433 |
| error_sd_s^-1 | 0.0069841872 |
| error_5th_percentile_s^-1 | -0.00968632826 |
| error_95th_percentile_s^-1 | 0.0110746133 |
| correlation_with_predictions_dimensionless | -0.0223321965 |

![Residual analysis](figures/residual_analysis.png)

*Figure: The selected model has a small mean prediction error and little linear association between residuals and predicted values.*

