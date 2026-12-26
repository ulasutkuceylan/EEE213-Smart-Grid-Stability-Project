---
layout: default
title: "Smart Grid Stability Prediction and Nonlinear Numerical Analysis"
---

# Smart Grid Stability Prediction and Nonlinear Numerical Analysis

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

## Project purpose

Electrical-grid studies must answer both operating-point and stability questions. This project uses numerical computation and supervised machine learning to investigate them separately.

<div class="explain-grid">
<div><strong>Numerical question</strong><p>What voltage and phase angle satisfy specified active and reactive power in a lossless AC network? Compare nonlinear solvers using equal inputs and a common residual tolerance.</p></div>
<div><strong>Prediction question</strong><p>Can reaction delays, normalized power and control coefficients predict the continuous simulated stability margin? Compare regression models using training-only cross-validation and the same held-out observations.</p></div>
<div><strong>Engineering interpretation</strong><p>Calculate a valid operating point, quantify prediction error, and assess sign mistakes near the stability boundary. Neither study alone establishes the security of a real grid.</p></div>
</div>

## Numerical abstract
A lossless AC power-flow operating point is calculated from specified active and reactive power injections using Newton–Raphson and Broyden, with an independent Brent check. This study is separate from the data-driven dynamic stability analysis. Newton obtains a receiving-end voltage of 0.739007765 p.u. and phase angle −0.447832773 rad.

## Machine learning abstract
The expanded study compares Kernel Ridge, Extra Trees, Multilayer Perceptron, Histogram Gradient Boosting and Gaussian Process regressors on the UCI electrical grid stability data. Training-only cross-validation selects Gaussian Process Regression; the lowest observed held-out MAE belongs to Gaussian Process Regression (0.00467094222 s⁻¹). The primary comparison uses benchmark-relative R²_OS against the training-mean dummy; conventional R² is shown separately for the learned models, with the exact dummy value in the baseline audit. Model selection uses CV MAE, not either R² definition. Simulated data cannot establish real-world reliability.

## How the two studies are connected
Both studies concern computational analysis of electrical grids. The numerical study calculates a steady-state operating point from physical equations. The machine-learning study estimates a simulated dynamic-stability indicator from features. They answer different questions: the numerical voltage is not an input to the regressors, and numerical convergence is not evidence of dynamic stability.

**How to read this project:**

- [Numerical study](numerical.html): start with the physical equations and inputs, follow the worked first update, and compare the convergence and verification evidence.
- [Model study](model.html): start with the dataset and exploratory statistics, follow the training and cross-validation protocol, and compare the held-out results.
- [Reproducibility](code.html): trace the results to Python, the included dataset, tables and figures.

## Project pages
<div class="project-grid">
<a class="project-card" href="numerical.html"><strong>Numerical study</strong><span>AC power flow, solver convergence and independent verification.</span></a>
<a class="project-card" href="model.html"><strong>Dataset and model comparison</strong><span>Five regression models, their errors and diagnostic evidence.</span></a>
<a class="project-card" href="presentation.html"><strong>Presentation</strong><span>Course slides and original walkthrough.</span></a>
<a class="project-card" href="code.html"><strong>Code and reproducibility</strong><span>Run commands, source references and AI-use disclosure.</span></a>
</div>
