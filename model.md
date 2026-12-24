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
| Recorded experiment CSV SHA-256 (raw file bytes) | 02bcd212dc31b6d1b9acbf8d7f7e722a50da917ae204ba34d9dbd3d824d2e255 |

The CSV in Git uses LF line endings, while the original Windows execution used CRLF line endings. The raw checksum recorded by an experiment can depend on its checkout environment. The two canonical byte-level checksums differ only by line endings, and the recorded checksum must match one of them before recomputing the baseline.

| Quantity | Value |
|---|---:|
| Canonical LF SHA-256 | 02bcd212dc31b6d1b9acbf8d7f7e722a50da917ae204ba34d9dbd3d824d2e255 |
| Canonical CRLF SHA-256 | 7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83 |

**Split balance (recomputed from the included CSV):**

| Split | Non-positive stab (count) | Positive stab (count) |
|---|---:|---:|
| Training | 2,896 | 5,104 |
| Test | 724 | 1,276 |

The target sign is used only to stratify the random split and evaluate sign-based diagnostics; stabf is excluded from the features.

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
- **Histogram Gradient Boosting (HGB):** fits an additive sequence of trees to improve the current prediction. Histogram binning reduces split-search cost; each new tree corrects the previous ensemble's loss gradient (residual for squared loss). Learning rate controls update size, maximum leaf nodes controls tree complexity. Unlike Extra Trees, the trees are trained sequentially, not independently averaged.
- **Gaussian Process Regression (GPR):** places a Gaussian process prior on the latent target function. The Matérn covariance captures smooth nonlinear dependencies between standardized inputs. The grid tunes the covariance length scale and diagonal noise parameter; the internal kernel optimizer is disabled so the same training-only CV protocol selects these values. The posterior mean is calculated using a Cholesky solve, without explicit matrix inversion. GPR offers model-based posterior uncertainty in principle, but this study compares point predictions and does not claim calibrated uncertainty.
- **Dummy mean:** predicts the training-target mean for every sample. It has no tuned settings and is a reference, not an additional trained nonlinear model.

KRR, MLP and GPR scale both input features and the target within each fit; predictions are inverse-transformed before scoring in the original target unit. Extra Trees and HGB use pipelines without scaling. The split is stratified by the target sign; the CV splitter is shuffled KFold (not stratified KFold). Each candidate uses the same training folds and mean absolute error. Hyperparameters are selected by the lowest mean CV MAE, never by test MAE. After the search, the best settings are refitted on the training data and the test predictions are evaluated. See [run.py](run.py) for complete search grids and fixed settings.


### How the approaches differ

| Method | Core prediction rule | What it can learn / practical limitation |
|---|---|---|
| Kernel Ridge | k(x,X)(K + αI)⁻¹y | Smooth similarity-based response; dense kernel matrix |
| Extra Trees | Average of randomized tree predictions | Nonlinear interactions; piecewise predictions and variance |
| Multilayer Perceptron | Composition of affine layers and nonlinear activations | Distributed nonlinear features; tuning and optimization sensitivity |
| Histogram Gradient Boosting | F_new(x) = F_old(x) + η h(x) | Sequential error correction; tree complexity and shrinkage matter |
| Gaussian Process | k(x,X)(K + αI)⁻¹y in standardized coordinates | Probabilistic covariance model with Matérn kernel; dense training and kernel assumptions |

KRR and GPR have related kernel-matrix prediction equations but different modeling interpretations: the former solves a regularized regression objective, while the latter defines a prior and posterior distribution. The shared algebra is intentional, and their kernels and hyperparameters differ. The KRR RBF kernel is exp(−γ‖x−x′‖²); increasing γ narrows the similarity neighborhood. The Matérn kernel uses a characteristic length scale to describe covariance decay and a smoothness parameter to define its shape. Extra Trees predicts the arithmetic mean of independently randomized trees, whereas HGB adds trees sequentially to correct remaining loss gradients. MLP learns weighted nonlinear transformations with ReLU and a linear output; its layer sizes and regularization are selected in training CV. HGB is a supervised tree-ensemble model, not an additional standalone gradient-descent numerical experiment.

## EDA decisions and validation protocol

- No missing input values were found, so imputation was unnecessary.
- Identical feature-vector duplicates were checked before splitting.
- The redundant p1 feature was removed because power parameters sum to zero.
- The target-derived stabf feature was excluded to prevent leakage.
- Kernel Ridge, MLP and Gaussian Process use input and target scaling within each fit; Extra Trees and Histogram Gradient Boosting use pipelines without scaling.
- A stratified random split uses the stability-label sign, with the seed and split counts reported in the data audit.
- The exploratory statistics summarize the full retained dataset descriptively; they are not fitted transformations or model selection scores. The same shuffled training-only KFold folds and MAE score apply to the dummy and all trained models. The displayed CV standard deviation describes fold-to-fold variability, not a confidence interval.
- The instructor requested an expanded comparison after the original presentation. The original three model grids and the dataset split are unchanged; the new models and their grids were fixed before the expanded run. All five models were refit and evaluated under the same protocol. The original test outcomes had been observed previously; this reused holdout is not a new independent test.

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

### Histogram Gradient Boosting

| Quantity | Value |
|---|---:|
| Hyperparameter candidates (count) | 4 |
| Boosting learning rate (dimensionless) | 0.1 |
| Maximum leaf nodes per tree (count) | 31 |

### Gaussian Process Regression

| Quantity | Value |
|---|---:|
| Hyperparameter candidates (count) | 4 |
| Matérn length scale (standardized-input units; dimensionless) | 5 |
| Gaussian Process diagonal noise variance α (standardized-target units squared; dimensionless) | 0.03 |

**Search grids (training CV only):**

| Model | Parameter | Candidate values |
|---|---|---|
| Kernel Ridge Regression | Regularization α (dimensionless) | 0.01; 0.1 |
| Kernel Ridge Regression | RBF kernel γ (dimensionless) | 0.02; 0.1 |
| Extra Trees Regression | Maximum feature fraction (dimensionless) | 0.7; 1 |
| Extra Trees Regression | Minimum leaf samples (count) | 1; 3 |
| Multilayer Perceptron | Hidden-layer neurons (counts) | (64, 32); (128, 64) |
| Multilayer Perceptron | Regularization α (dimensionless) | 0.0001; 0.001 |
| Histogram Gradient Boosting | Boosting learning rate (dimensionless) | 0.05; 0.1 |
| Histogram Gradient Boosting | Maximum leaf nodes per tree (count) | 15; 31 |
| Gaussian Process Regression | Matérn length scale (standardized-input units; dimensionless) | 2; 5 |
| Gaussian Process Regression | Gaussian Process diagonal noise variance α (standardized-target units squared; dimensionless) | 0.001; 0.03 |

Fixed settings for all methods (not tuned on the test set):

**Kernel Ridge Regression**

| Quantity | Value |
|---|---:|
| kernel | RBF |

**Extra Trees Regression**

| Quantity | Value |
|---|---:|
| Trees (count) | 200 |

**Multilayer Perceptron**

| Quantity | Value |
|---|---:|
| activation | ReLU |
| optimizer | Adam |
| Maximum training iterations (count) | 600 |
| Early stopping enabled | Yes |
| Early-stopping patience (count) | 25 |

**Histogram Gradient Boosting**

| Quantity | Value |
|---|---:|
| Maximum boosting iterations (count) | 400 |
| Minimum leaf samples (count) | 20 |
| L2 regularization (dimensionless) | 0.1 |
| Early stopping enabled | No |

**Gaussian Process Regression**

| Quantity | Value |
|---|---:|
| Matérn smoothness ν (dimensionless) | 2.5 |
| Internal kernel optimizer | None (grid-selected) |

## Unified model comparison
The table is the central evidence for model choice. Every method uses the same training and test split; the mean-only dummy has no optimized hyperparameters. The chart immediately below uses the same stored MAE and R²_OS values.

| Model | CV mean MAE ↓ (s⁻¹) | CV SD (s⁻¹) | Test MAE ↓ (s⁻¹) | Test RMSE ↓ (s⁻¹) | Test R²_OS vs training-mean dummy ↑ (dimensionless) |
|---|---:|---:|---:|---:|---:|
| Dummy mean | 0.0312247088 | 0.000378947893 | 0.0315071124 | 0.0373023864 | 0 |
| Kernel Ridge Regression | 0.00493712508 | 5.17456239 × 10⁻⁵ | 0.00477509811 | 0.00742123332 | 0.960419713 |
| Extra Trees Regression | 0.00831824372 | 0.000176992003 | 0.00802490307 | 0.010636806 | 0.9186890102 |
| Multilayer Perceptron | 0.00493407551 | 5.38996764 × 10⁻⁵ | 0.00471150385 | 0.00698872088 | 0.9648987842 |
| Histogram Gradient Boosting | 0.00590498924 | 0.000109898097 | 0.00563276297 | 0.00759423586 | 0.9585528254 |
| **Gaussian Process Regression** | **0.00479131082** | 6.96260998 × 10⁻⁵ | **0.00467094222** | 0.00731791509 | 0.961514113 |

![mae](figures/mae.png)

*Figure: Both panels use the same held-out comparison table, including the dummy. The left panel shows MAE; Gaussian Process Regression has the lowest observed error. The right panel shows benchmark-relative test R²_OS; the dummy is exactly zero, all five regressors lie in the unit interval, and higher is better. Teal identifies Gaussian Process Regression, selected using training CV only.*


**Selected settings (from the same training-only search):**

| Model | Best settings |
|---|---|
| Dummy mean | Training-target mean; no tuning |
| Kernel Ridge Regression | Regularization α (dimensionless) = 0.1; RBF kernel γ (dimensionless) = 0.1 |
| Extra Trees Regression | Maximum feature fraction (dimensionless) = 1; Minimum leaf samples (count) = 1 |
| Multilayer Perceptron | Regularization α (dimensionless) = 0.0001; Hidden-layer neurons (counts) = 128, 64 |
| Histogram Gradient Boosting | Boosting learning rate (dimensionless) = 0.1; Maximum leaf nodes per tree (count) = 31 |
| Gaussian Process Regression | Matérn length scale (standardized-input units; dimensionless) = 5; Gaussian Process diagonal noise variance α (standardized-target units squared; dimensionless) = 0.03 |

This is the primary comparison table: every row uses the same split and CV folds. Down arrows mean lower is better; up arrows mean higher is better. Bold CV mean MAE identifies the chosen model. Exact unrounded results remain in [results.json](results.json).

**Test R²_OS (benchmark-relative out-of-sample R²):** The unified table uses the test squared error of the training-mean dummy as a common denominator. This answers how much each model improves on a feasible reference predictor. The dummy is exactly zero by definition, and all five fitted models achieve scores between zero and one in this experiment. The score is not universally bounded below: a worse model could score below zero. It is mathematically the MSE skill score, and is distinct from the standard scikit-learn test R². See [13] in the [references](code.html#references) for the model-comparison definition.

**Standard test R²:** For completeness, conventional test-mean R² values for the five trained methods are shown in the [held-out and validation comparison](#held-out-and-validation-comparison); their values are also between zero and one. The dummy's unmodified conventional value is available in [results.json](results.json) (it is slightly negative, as explained in the [baseline audit](#mean-baseline)). The two metrics are not interchangeable, and neither is a classification accuracy.

## Understanding the metrics

Let y denote an actual target value, ŷ its predicted value, n the count of evaluated samples, and ȳ the mean of the actual values in that evaluation set.

| Metric | Definition | Interpretation |
|---|---|---|
| MAE (s⁻¹) | Σ abs(ŷ − y) / n | Average size of absolute prediction errors; lower is better. Primary selection metric. |
| RMSE (s⁻¹) | √(Σ(ŷ − y)² / n) | Penalizes larger errors more strongly; lower is better. |
| Standard test R² (dimensionless) | 1 − SSE/SST, where SSE = Σ(ŷ − y)² and SST = Σ(y − ȳ)² | Relative squared-error fit; higher is better. A perfect prediction gives 1; 0 matches the evaluation-set mean reference in squared error; a larger SSE than SST gives a negative value. Not classification accuracy. |
| Test R²_OS (dimensionless) | 1 − model test SSE / dummy test SSE (equivalently 1 − model test MSE / dummy test MSE) | Held-out squared-error reduction relative to the fitted training-mean dummy. Dummy = 0; perfect prediction = 1; a worse model could score below zero. Also called MSE skill. |
| CV mean MAE / SD (s⁻¹) | Mean and population standard deviation of the fold MAEs | Mean is the selection metric; SD indicates variability across folds. |
| Near-boundary MAE (s⁻¹) | MAE restricted to actual targets whose absolute value is within the stated threshold | Small errors near the stability boundary matter because they may reverse the predicted sign. |
| Balanced accuracy (dimensionless) | Average of stable-class recall and unstable-class recall | Sign-based secondary classification diagnostic, not the regression training objective. |
| False-stable count | Actual unstable (y > 0), predicted non-positive (ŷ ≤ 0) | An unsafe sign error; assess together with both class recalls. |
| Baseline improvement (%) | 100 × (1 − model test MAE / dummy test MAE) | Relative reduction in MAE, not percent accuracy. |

**When is the range 0–1 guaranteed?** For ordinary least squares with an intercept, evaluated on the same nonconstant training data used for fitting, the residual squared error cannot exceed the mean-only fit’s squared error; therefore the in-sample coefficient of determination lies between zero and one. This guarantee does not extend to arbitrary predictions on held-out data or arbitrary nonlinear models. Squared Pearson correlation also lies between zero and one when defined, but it is a different quantity and is undefined for constant dummy predictions. It is not substituted for predictive R² in this study.

For near-zero numerical values, scientific notation preserves the sign and exponent. For R², the tables show ordinary decimals to prevent exponent confusion. Values are rounded only for display; selection uses full precision.

See also the [R² metric documentation for the installed scikit-learn release](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.r2_score.html).

### Worked score calculation: selected model

These quantities are generated from the same saved RMSE values and the independently recomputed test baseline; the primary score and standard score use different denominators.

| Quantity | Value |
|---|---:|
| Test observations (count) | 2,000 |
| Selected model test RMSE (s⁻¹) | 0.00731791509 |
| Selected model test SSE (s⁻²) | 0.107103763 |
| Dummy test SSE (s⁻²) | 2.78293606 |
| Test-mean SST (s⁻²) | 2.78282774 |
| Test R²_OS vs training-mean dummy (dimensionless) | 0.961514113 |
| Standard test R² (dimensionless) | 0.961512615 |

SSE = count × RMSE². The training-mean benchmark is a feasible prediction using training labels alone; the test-mean reference only defines the conventional score. Both scores are independently computed and explicitly named. The standard dummy result is retained in the raw outputs, not relabelled as zero.

## Held-out and validation comparison

| Metric | Kernel Ridge Regression | Extra Trees Regression | Multilayer Perceptron | Histogram Gradient Boosting | Gaussian Process Regression |
|---|---:|---:|---:|---:|---:|
| Validation MAE (s⁻¹) | 0.00493712508 | 0.00831824372 | 0.00493407551 | 0.00590498924 | **0.00479131082** |
| Test MAE (s⁻¹) | 0.00477509811 | 0.00802490307 | 0.00471150385 | 0.00563276297 | **0.00467094222** |
| Test RMSE (s⁻¹) | 0.00742123332 | 0.010636806 | **0.00698872088** | 0.00759423586 | 0.00731791509 |
| Standard test R² (dimensionless) | 0.9604181723 | 0.9186858453 | **0.9648974179** | 0.9585512121 | 0.961512615 |
| CV MAE standard deviation (s⁻¹) | **5.17456239 × 10⁻⁵** | 0.000176992003 | 5.38996764 × 10⁻⁵ | 0.000109898097 | 6.96260998 × 10⁻⁵ |
| Near-boundary MAE (s⁻¹) | 0.00332949127 | 0.00606078674 | 0.00372254441 | 0.00525172316 | **0.00323311096** |
| False-stable predictions (count) | 25 | 32 | **21** | 45 | **21** |
| Balanced accuracy (dimensionless) | 0.971557353 | 0.938427666 | **0.975887182** | 0.944383346 | **0.975887182** |
| Training MAE (s⁻¹) | 0.0031303825 | 4.23923201 × 10⁻¹⁴ | 0.00288379634 | 0.00209395728 | 0.0032032402 |
| Test minus training MAE (s⁻¹) | 0.00164471561 | 0.00802490307 | 0.00182770751 | 0.00353880569 | 0.00146770202 |
| Improvement over baseline (%) | 84.8443804 | 74.5298682 | 85.0462213 | 82.1222494 | **85.1749594** |

Bold entries mark the best observed value among trained models for metrics with a preferred direction.

## Mean baseline

| Quantity | Value |
|---|---:|
| Test MAE (s⁻¹) | 0.0315071124 |
| Test RMSE (s⁻¹) | 0.0373023864 |
| Training MAE (s⁻¹) | 0.0312221443 |
| Near-boundary MAE (s⁻¹) | 0.0152833447 |
| Balanced accuracy (dimensionless) | 0.5 |
| False-stable predictions (count) | 0 |
| Unstable recall (dimensionless) | 1 |
| CV mean MAE (s⁻¹) | 0.0312247088 |
| CV MAE standard deviation (s⁻¹) | 0.000378947893 |
| Test R²_OS vs training-mean dummy (dimensionless) | 0 |

**The baseline reference score is zero.** The dummy predicts only the training-target mean. The benchmark-relative R²_OS compares every model with that same fitted dummy on the same test observations, so the dummy has exactly zero improvement over itself. No labels from the test set are used to fit the dummy.

### Independent numerical check of the reference definition
The following values are recomputed directly from the repository CSV using the original split and the mean-only dummy. No complex model is retrained and no test data is used for fitting.

| Quantity | Value |
|---|---:|
| Training mean (s⁻¹) | 0.0156843555055 |
| Test mean (s⁻¹) | 0.0159170779919 |
| Test SSE (s⁻²) | 2.78293605695 |
| Test SST (s⁻²) | 2.78282773744 |
| SSE/SST (dimensionless) | 1.0000389243 |
| Dummy **training** R² (dimensionless) | 0 |

The standard scikit-learn test R² for a constant fitted on the training mean can be slightly negative because the held-out mean differs from the training mean (SSE exceeds SST). That raw standard score is intentionally retained unchanged in [results.json](results.json) and the [console audit](console_output.txt); it is not the benchmark-relative R²_OS used in the unified comparison. No score is clipped and no test sample, split, seed, or prediction has been changed. A negative standard R² does not imply worse performance than random guessing. Run `python run.py --site-only` to print both definitions and `python verify_outputs.py --check-site` to verify the pages.

Under the sign rule, the dummy predicts every test case as unstable. Its zero false-stable count and perfect unstable recall are misleading in isolation: it fails to distinguish the stable class. Its balanced accuracy is at the chance reference level.

## Evidence-based comparison
Selected by training-only CV: **Gaussian Process Regression**. Lowest observed test MAE: **Gaussian Process Regression**. A different test winner is possible; do not retune using the test set.

- **Validation MAE (s⁻¹):** Gaussian Process Regression — 0.00479131082 (best observed among trained models).
- **Test MAE (s⁻¹):** Gaussian Process Regression — 0.00467094222 (best observed among trained models).
- **Test RMSE (s⁻¹):** Multilayer Perceptron — 0.00698872088 (best observed among trained models).
- **Standard test R² (dimensionless):** Multilayer Perceptron — 0.9648974179 (best observed among trained models).
- **CV MAE standard deviation (s⁻¹):** Kernel Ridge Regression — 5.17456239 × 10⁻⁵ (best observed among trained models).
- **Near-boundary MAE (s⁻¹):** Gaussian Process Regression — 0.00323311096 (best observed among trained models).
- **False-stable predictions (count):** Multilayer Perceptron, Gaussian Process Regression — 21 (best observed among trained models).
- **Balanced accuracy (dimensionless):** Multilayer Perceptron, Gaussian Process Regression — 0.975887182 (best observed among trained models).
- **Improvement over baseline (%):** Gaussian Process Regression — 85.1749594 (best observed among trained models).

**Selection strength:** Gaussian Process Regression has the smallest mean CV MAE; Multilayer Perceptron is next. Their difference is 0.000142764692 s⁻¹. Fold standard deviations are descriptive, not a paired significance test; the observed winner is not necessarily universally superior.

**Model-specific interpretation (observed evidence, not a causal proof):**
- **Kernel Ridge Regression:** test MAE 0.00477509811 s⁻¹; test minus training MAE 0.00164471561 s⁻¹. Its RBF similarity and regularization favor smooth relationships.
- **Extra Trees Regression:** test MAE 0.00802490307 s⁻¹; test minus training MAE 0.00802490307 s⁻¹. Independent randomized partitions can fit complex interactions but may generalize poorly if leaves are too small.
- **Multilayer Perceptron:** test MAE 0.00471150385 s⁻¹; test minus training MAE 0.00182770751 s⁻¹. Hidden activations can represent nonlinear joint effects of time delays and control parameters.
- **Histogram Gradient Boosting:** test MAE 0.00563276297 s⁻¹; test minus training MAE 0.00353880569 s⁻¹. Sequential residual correction can reduce bias; shrinkage and leaf constraints help limit overfitting.
- **Gaussian Process Regression:** test MAE 0.00467094222 s⁻¹; test minus training MAE 0.00146770202 s⁻¹. Matérn covariance models nearby inputs as related; the selected length scale and noise variance control smoothness and regularization.

The primary ranking is by CV MAE, not R², balanced accuracy, or a visual impression from the figures. The diagnosis of why methods differ is a plausible interpretation of the model structures, not an ablation proof.

![predictions](figures/predictions.png)

*Figure: Horizontal axis: actual stab; vertical axis: predicted stab, both in s⁻¹. Each point is a held-out prediction. The diagonal means exact prediction; departures show error. Multilayer Perceptron has the lowest test RMSE, not necessarily the lowest MAE.*


## Learning curve

![Learning curve](figures/learning_curve.png)

*Figure: For Gaussian Process Regression, mean validation MAE changes from 0.00651062971 to 0.00479131082 s⁻¹ as training observations increase.*


| Training count | Training MAE (s⁻¹) | Validation MAE (s⁻¹) | Validation SD (s⁻¹) | Gap (s⁻¹) |
|---:|---:|---:|---:|---:|
| 1,280 | 0.00319066281 | 0.00651062971 | 0.000104829753 | 0.0033199669 |
| 2,560 | 0.00323092658 | 0.0056396348 | 0.000169225278 | 0.00240870821 |
| 3,840 | 0.00323087288 | 0.00521759684 | 0.000154013616 | 0.00198672396 |
| 5,120 | 0.00321376927 | 0.00499030186 | 0.000121713048 | 0.00177653259 |
| 6,400 | 0.00320653715 | 0.00479131082 | 6.96260998 × 10⁻⁵ | 0.00158477367 |

The learning curve uses the CV-selected model with fixed hyperparameters and training-only folds. The band represents one fold standard deviation either side of the mean, not a confidence interval. The first-to-last validation error and gap are compared below; a decreasing validation error with a narrowing gap suggests benefit from additional data. The learning-curve score can differ slightly from grid-search CV because learning_curve shuffles the order of the training observations.

First-to-last validation MAE: 0.00651062971 to 0.00479131082 s⁻¹; gap: 0.0033199669 to 0.00158477367 s⁻¹. Validation error decreases and the gap narrows, consistent with a remaining variance limitation; more data may help.

## Quantitative residual analysis

![residuals](figures/residuals.png)

*Figure: Horizontal axis: predicted minus actual stab (s⁻¹); vertical axis: test observations per bin (count). All models use the same bins; Multilayer Perceptron has the lowest test RMSE, which reflects large errors more strongly than MAE.*



Prediction error (residual) is defined as predicted minus actual stability. Positive values are overpredictions; negative values are underpredictions. A small mean error and weak linear correlation with predictions do not establish that individual errors are small, homoscedastic, independent or normally distributed.

| Quantity | Value |
|---|---:|
| Mean prediction error (s⁻¹) | 8.8178573 × 10⁻⁵ |
| Median prediction error (s⁻¹) | −0.000221374808 |
| Prediction error standard deviation (s⁻¹) | 0.00731738381 |
| 5th percentile (s⁻¹) | −0.0105243039 |
| 95th percentile (s⁻¹) | 0.0124563155 |
| Correlation with predictions (dimensionless) | 0.00283432718 |

![Residual analysis](figures/residual_analysis.png)

*Figure: Mean error for Gaussian Process Regression is 8.8178573 × 10⁻⁵ s⁻¹; the horizontal line is zero error.*


## Permutation importance for the CV-selected model

![importance](figures/importance.png)

*Figure: tau4 has the greatest measured permutation importance for Gaussian Process Regression; predictive dependence is not causation.*


| Quantity | MAE increase (s⁻¹) |
|---|---:|
| tau4 | 0.0114060287 |
| tau1 | 0.0112696205 |
| tau3 | 0.0110668228 |
| tau2 | 0.0106052995 |
| g3 | 0.0103466115 |
| g2 | 0.0103016499 |
| g4 | 0.0102589704 |
| g1 | 0.0101566689 |
| p3 | 5.32695299 × 10⁻⁵ |
| p4 | 1.03558029 × 10⁻⁵ |
| p2 | 2.74929128 × 10⁻⁶ |

Importance is the mean change in test MAE after shuffling one feature while holding the fitted model fixed. Larger positive values suggest greater predictive dependence. If a permutation importance is negative, shuffling slightly reduced measured error in that finite sample; this would not establish a harmful physical effect. In this expanded run, the power-parameter importances are close to zero, while reaction delays and elasticity-related coefficients have substantially larger measured importance. Correlated or redundant inputs can also affect the estimates. No causal interpretation is justified.

## Discussion and conclusion

**Chosen model:** Gaussian Process Regression minimizes mean training-only cross-validation MAE (0.00479131082 s⁻¹). Its test MAE is 0.00467094222 s⁻¹, test RMSE is 0.00731791509 s⁻¹, and standard test R² is 0.961512615 (dimensionless). Its MAE reduction versus the dummy is 85.1749594%. The lowest observed test MAE belongs to Gaussian Process Regression; the highest standard test R² belongs to Multilayer Perceptron. MAE weighs absolute errors equally, whereas RMSE and R² use squared errors. Different winners are therefore possible. These are observed results on the same split, not independent validation.

**Engineering trade-off:** Gaussian Process Regression achieves the smallest near-boundary MAE (0.00323311096 s⁻¹), whereas the minimum false-stable count (21) is attained by Multilayer Perceptron, Gaussian Process Regression. The selected model produces 21 false-stable predictions (count), so prediction error can still reverse the stability sign. No model is established as safe for autonomous real-world decisions.

**Limitations:** The dataset is simulated and covers one model of grid topology and control. The five-model comparison extends the original study after feedback, so the original held-out sample was already observed; it is not a new independent test. New model choices and grids were fixed before running this extension; selection remains CV-only. Exact kernel training is computationally expensive. Generalization requires fresh simulation scenarios and real-system validation.
