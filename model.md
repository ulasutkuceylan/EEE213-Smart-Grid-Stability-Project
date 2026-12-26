---
layout: default
title: "Dataset and machine learning comparison"
---

# Dataset and machine learning comparison

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

<div class="jump-links"><strong>On this page</strong><a href="#data-and-task">Data and task</a><a href="#dataset-audit">Dataset audit</a><a href="#exploratory-statistics">Exploratory statistics</a><a href="#eda-decisions-and-validation-protocol">EDA and validation decisions</a><a href="#models-and-validation">Models and validation</a><a href="#selected-hyperparameters">Selected hyperparameters</a><a href="#unified-model-comparison">Unified model comparison</a><a href="#understanding-the-metrics">Understanding the metrics</a><a href="#mean-baseline">Mean baseline</a><a href="#learning-curve">Learning curve</a><a href="#quantitative-residual-analysis">Residual analysis</a><a href="#permutation-importance-for-the-cv-selected-model">Permutation importance</a><a href="#discussion-and-conclusion">Conclusion</a></div>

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

<div class="explain-grid">
  <div><strong>Completeness</strong><p>0 missing cells. No missing-value imputation was needed.</p></div>
  <div><strong>Uniqueness</strong><p>0 duplicate rows; 0 repeated feature rows removed. All retained observations are used in the split.</p></div>
  <div><strong>Data integrity</strong><p>Verified against the recorded experiment dataset. The same observations are used for the baseline and all model comparisons.</p></div>
</div>

**Why this matters:** These checks establish data completeness, uniqueness and consistency before comparing models. They do not prove that the simulated data represent real electrical grids. [Technical integrity check and file fingerprints](code.html#dataset-integrity-verification) are available for reproduction.


**Split balance (recomputed from the included CSV):**

| Split | Non-positive stab (count) | Positive stab (count) |
|---|---:|---:|
| Training | 2,896 | 5,104 |
| Test | 724 | 1,276 |

The target sign is used only to stratify the random split and evaluate sign-based diagnostics; stabf is excluded from the features.

## Exploratory statistics

Exploratory data analysis (EDA) describes the data before interpreting model results. This table reports the observed range, average and linear relationship between each retained variable and the target, stab. It helps check units and input scales, identify weak linear relationships and motivate nonlinear modelling. It is **not** a table of model accuracy, predictions or feature importance.

<div class="explain-grid">
  <div><strong>Min and max</strong><p>Smallest and largest observed values, in the variable's own unit.</p></div>
  <div><strong>Mean</strong><p>Arithmetic average of the retained observations. It describes the centre of the observed values.</p></div>
  <div><strong>Pearson r</strong><p>Signed, dimensionless linear association with stab: positive indicates a tendency to increase together; negative indicates an opposite tendency; near zero indicates little linear association.</p></div>
</div>

<div class="equation-block">
  <div class="equation-label">Pearson correlation of a feature x with target y = stab</div>
  <div class="equation-line">r = <span class="fraction"><span>Σ (xᵢ − x̄)(yᵢ − ȳ)</span><span>√[Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²]</span></span></div>
  <div class="equation-note">−1 ≤ r ≤ +1. This is a correlation coefficient, not the predictive R² score.</div>
</div>

The values below are rounded to four decimal places for legibility. Full-precision results are printed by the script and retained in [results.json](results.json) under machine_learning.eda.

| Variable | Unit | Min | Max | Mean | Pearson r with stab (dimensionless) |
|---|---|---:|---:|---:|---:|
| tau1 | s | 0.5008 | 9.9995 | 5.2500 | 0.2758 |
| tau2 | s | 0.5001 | 9.9998 | 5.2500 | 0.2910 |
| tau3 | s | 0.5008 | 9.9995 | 5.2500 | 0.2807 |
| tau4 | s | 0.5005 | 9.9994 | 5.2500 | 0.2786 |
| p2 | s⁻² | −1.9999 | −0.5001 | −1.2500 | 0.0063 |
| p3 | s⁻² | −1.9999 | −0.5001 | −1.2500 | −0.0033 |
| p4 | s⁻² | −1.9999 | −0.5000 | −1.2500 | −0.0208 |
| g1 | s⁻¹ | 0.0500 | 0.9999 | 0.5250 | 0.2828 |
| g2 | s⁻¹ | 0.0501 | 0.9999 | 0.5250 | 0.2936 |
| g3 | s⁻¹ | 0.0501 | 1.0000 | 0.5250 | 0.3082 |
| g4 | s⁻¹ | 0.0500 | 0.9999 | 0.5250 | 0.2792 |
| **stab (target)** | s⁻¹ | −0.0808 | 0.1094 | 0.0157 | 1.0000 |

### How to interpret this table

- **Reaction delays (tau):** Pearson correlations range from 0.2758 to 0.2910. In this dataset, larger delays tend to accompany higher stab, but the association is not strong enough to predict stability alone.
- **Control coefficients (g):** correlations range from 0.2792 to 0.3082; g3 has the largest absolute feature correlation (0.3082).
- **Power parameters (p):** the largest absolute correlation is 0.0208. This suggests weak individual linear association, not that power is physically irrelevant or has no nonlinear interactions.
- **Target (stab):** its correlation with itself is 1.0000 by definition. It is included for descriptive context only and never used as an input feature.

<div class="callout"><strong>Why retain the power features?</strong><p>Pearson r detects linear association only. A variable with small r may still help a nonlinear model through interactions. The EDA is descriptive across the retained dataset, not a fitted transformation or a test-based feature-selection rule. Only p1 (redundancy) and stabf (target leakage) are excluded. The later permutation-importance figure measures a different quantity: increase in model MAE after shuffling one fitted input.</p></div>

## EDA decisions and validation protocol

### Training and evaluation workflow

1. **Inspect and clean.** Check missing cells and duplicate feature vectors; no imputation was needed.
2. **Define the inputs and target.** Exclude p1 because power balance makes it redundant; exclude stabf because it is derived from stab. Retain the remaining 11 features and continuous target stab.
3. **Hold out the test data.** Use the original sign-stratified random split: 8,000 training observations and 2,000 test observations, random seed 42 (dimensionless).
4. **Tune inside training data only.** Use 5 shuffled KFold folds. KRR, MLP and GPR scale inputs and target within each fit; Extra Trees and HGB do not require scaling. Evaluate every candidate by mean CV MAE.
5. **Refit and evaluate.** Refit selected settings on the full training set, then calculate held-out MAE, RMSE, both R² definitions and sign-based diagnostics on the same test observations.
6. **Interpret.** Inspect learning curve, residuals and permutation importance for the CV-selected model. Do not retune based on the test results.

The exploratory statistics describe the full retained dataset; they are not a fitted transformation or a model-selection score. Cross-validation standard deviation describes fold-to-fold variability, not a confidence interval.

The instructor requested an expanded comparison after the original presentation. The original three model grids and dataset split are unchanged; the new model grids were fixed before the expanded run. All five models were refit under the same protocol. The original test outcomes had already been observed; the reused holdout is not a new independent test.

## Models and validation

### Kernel Ridge — smooth similarity

KRR combines similarity to training observations with a regularization penalty. The RBF (radial basis function) kernel assigns higher similarity to nearby standardized inputs.

<div class="equation-block"><div class="equation-label">RBF similarity and fitted prediction (standardized coordinates)</div><div class="equation-line">k(x, x′) = exp(−γ‖x − x′‖²)</div><div class="equation-line">ŷ(x) = k(x, X)(K + αI)⁻¹y</div><div class="equation-note">X and y denote the standardized training inputs and target; K is the kernel matrix. α controls regularization, γ controls the similarity radius.</div></div>

### Extra Trees — independent randomized trees

Each regression tree learns feature partitions using randomized split thresholds. Averaging the trees reduces dependence on any single tree.

<div class="equation-block"><div class="equation-label">Ensemble prediction</div><div class="equation-line">ŷ(x) = <span class="fraction"><span>Σ hₜ(x)</span><span>T</span></span></div><div class="equation-note">hₜ is one fitted tree and T is the number of trees. Maximum feature fraction and minimum leaf size control the search and complexity.</div></div>

### Multilayer Perceptron — nonlinear neural network

Hidden layers combine weighted inputs and nonlinear ReLU activations; the regression output is linear. Adam adjusts weights during training; L2 regularization and early stopping help control overfitting.

<div class="equation-block"><div class="equation-label">Hidden-layer transformation</div><div class="equation-line">hₗ = ReLU(Wₗ hₗ₋₁ + bₗ)</div><div class="equation-note">W and b are learned weights and biases; ReLU replaces negative activations with zero. The selected architecture and regularization appear below.</div></div>

### Histogram Gradient Boosting — sequential error correction

Histogram binning reduces the cost of split search. New trees are trained sequentially to correct the loss gradient (the residual for squared loss), unlike independently randomized Extra Trees.

<div class="equation-block"><div class="equation-label">Boosting update</div><div class="equation-line">Fₘ(x) = Fₘ₋₁(x) + η hₘ(x)</div><div class="equation-note">η is the learning rate; hₘ is the latest tree. The maximum leaf count controls tree complexity.</div></div>

### Gaussian Process — covariance-based regression

GPR uses a Gaussian process prior on the latent target function. The Matérn kernel describes covariance between standardized input vectors. The candidate length scale and diagonal noise variance are selected by training-only CV; the internal kernel optimizer is disabled.

<div class="equation-block"><div class="equation-label">Posterior mean prediction (standardized coordinates)</div><div class="equation-line">ŷ(x) = k(x, X)(K + αI)⁻¹y</div><div class="equation-note">The expression represents a linear solve, not an explicit inverse. The implementation uses a Cholesky solve. This work assesses point prediction, not calibrated uncertainty.</div></div>

### Dummy mean — benchmark reference

Predict the training-target mean for every test sample. This intentionally simple reference has no tuned settings; its benchmark-relative R²_OS is zero by definition.

KRR, MLP and GPR scale both input features and the target within each fit; predictions are inverse-transformed before scoring in the original target unit. Extra Trees and HGB use pipelines without scaling. The split is stratified by the target sign; the CV splitter is shuffled KFold (not stratified KFold). Each candidate uses the same training folds and mean absolute error. Hyperparameters are selected by the lowest mean CV MAE, never by test MAE. After the search, the best settings are refitted on the training data and the test predictions are evaluated. See [run.py](run.py) for complete search grids and fixed settings.


### How the approaches differ

| Method | Core prediction rule | What it can learn / practical limitation |
|---|---|---|
| Kernel Ridge | k(x,X)(K + αI)⁻¹y | Smooth similarity-based response; dense kernel matrix |
| Extra Trees | Average of randomized tree predictions | Nonlinear interactions; piecewise predictions and variance |
| Multilayer Perceptron | Composition of affine layers and nonlinear activations | Distributed nonlinear features; tuning and optimization sensitivity |
| Histogram Gradient Boosting | F_new(x) = F_old(x) + η h(x) | Sequential error correction; tree complexity and shrinkage matter |
| Gaussian Process | k(x,X)(K + αI)⁻¹y in standardized coordinates | Probabilistic covariance model with Matérn kernel; dense training and kernel assumptions |

KRR and GPR intentionally share related kernel-matrix algebra, but KRR solves a regularized regression objective while GPR defines a prior and posterior distribution. GPR is used here for its posterior mean only; predictive uncertainty was not validated. HGB is a supervised tree-ensemble model, not an additional standalone gradient-descent numerical experiment.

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
The table is the central evidence for model choice. Every predictor uses the same split and folds; the dummy has no tuned hyperparameters. The shared comparison uses benchmark-relative R²_OS. Conventional test R² for the five learned models is reported separately below. The chart below visualizes test MAE and R²_OS.

| Model | CV mean MAE ↓ (s⁻¹) | CV SD (s⁻¹) | Test MAE ↓ (s⁻¹) | Test RMSE ↓ (s⁻¹) | Test R²_OS vs dummy ↑ (dimensionless) |
|---|---:|---:|---:|---:|---:|
| Dummy mean | 0.0312247088 | 0.000378947893 | 0.0315071124 | 0.0373023864 | 0 |
| Kernel Ridge Regression | 0.00493712508 | 5.17456239 × 10⁻⁵ | 0.00477509811 | 0.00742123332 | 0.960419713 |
| Extra Trees Regression | 0.00831824372 | 0.000176992003 | 0.00802490307 | 0.010636806 | 0.9186890102 |
| Multilayer Perceptron | 0.00493407551 | 5.38996764 × 10⁻⁵ | 0.00471150385 | 0.00698872088 | 0.9648987842 |
| Histogram Gradient Boosting | 0.00590498924 | 0.000109898097 | 0.00563276297 | 0.00759423586 | 0.9585528254 |
| **Gaussian Process Regression** | **0.00479131082** | 6.96260998 × 10⁻⁵ | **0.00467094222** | 0.00731791509 | 0.961514113 |

<div class="callout"><strong>Which model is best?</strong><p>Gaussian Process Regression is selected by the lowest mean CV MAE (0.00479131082 s⁻¹) and the lowest observed test MAE belongs to Gaussian Process Regression (0.00467094222 s⁻¹). Multilayer Perceptron has the smallest test RMSE (0.00698872088 s⁻¹) and highest standard test R² (0.9648974179). Different metrics weight errors differently. Choose by training CV, not by the test ranking.</p></div>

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

**Standard test R²:** The standard score uses the test-target mean in its denominator; it is distinct from R²_OS. All trained regressors have positive standard test R² in this experiment. The mean dummy's exact conventional test result is reported in the baseline audit, without clipping or substituting the test mean as its prediction. It reflects the different training and test means, not a calculation error or random-guess benchmark. See the [baseline audit](#mean-baseline). Neither R² is a classification accuracy.

## Understanding the metrics

Let y denote an actual target value, ŷ its prediction, n the count of evaluated samples and ȳ the evaluation-set mean.

<div class="equation-block">
  <div class="equation-label">Mean absolute error (MAE, s⁻¹) — primary model-selection metric</div>
  <div class="equation-line">MAE = <span class="fraction"><span>Σ abs(ŷᵢ − yᵢ)</span><span>n</span></span></div>
  <div class="equation-label">Root mean squared error (RMSE, s⁻¹)</div>
  <div class="equation-line">RMSE = √[Σ(ŷᵢ − yᵢ)² / n]</div>
  <div class="equation-label">Standard test coefficient of determination (dimensionless)</div>
  <div class="equation-line">R² = 1 − <span class="fraction"><span>Σ(ŷᵢ − yᵢ)²</span><span>Σ(yᵢ − ȳ)²</span></span></div>
  <div class="equation-label">Benchmark-relative test R²_OS (dimensionless)</div>
  <div class="equation-line">R²<sub>OS</sub> = 1 − <span class="fraction"><span>SSE<sub>model</sub></span><span>SSE<sub>training-mean dummy</sub></span></span></div>
</div>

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

<div class="equation-block">
  <div class="equation-label">Substitute the selected model's recorded values (rounded here only for reading)</div>
  <div class="equation-line">SSE<sub>model</sub> = 2,000 × (0.00731791509)² = 0.107103763 s⁻²</div>
  <div class="equation-line">R²<sub>OS</sub> = 1 − <span class="fraction"><span>0.107103763</span><span>2.78293606</span></span> ≈ 0.961514113</div>
  <div class="equation-line">R² = 1 − <span class="fraction"><span>0.107103763</span><span>2.78282774</span></span> ≈ 0.961512615</div>
</div>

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
| Dummy conventional **test** R² (dimensionless; audit only) | −0.0000389243 |

The standard scikit-learn test R² for a constant fitted on the training mean can be slightly negative because the held-out mean differs from the training mean (SSE exceeds SST). For the training-mean dummy, SSE_dummy = SST_test + n_test × (mean_train − mean_test)². Hence its conventional R² is non-positive; its benchmark-relative R²_OS equals zero by definition. That raw standard score is intentionally retained unchanged in [results.json](results.json) and the [console audit](console_output.txt); it is not the benchmark-relative R²_OS used in the unified comparison. No score is clipped and no test sample, split, seed, or prediction has been changed. A negative standard R² does not imply worse performance than random guessing. Run `python run.py --site-only` to print both definitions and `python verify_outputs.py --check-site` to verify the pages.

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
