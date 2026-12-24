---
layout: default
title: "Smart Grid Stability Prediction and Nonlinear Numerical Analysis"
---

# Smart Grid Stability Prediction and Nonlinear Numerical Analysis

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

## Numerical abstract
A lossless AC power-flow operating point is calculated from specified active and reactive power injections using Newton–Raphson and Broyden, with an independent Brent check. This study is separate from the data-driven dynamic stability analysis. Newton obtains a receiving-end voltage of 0.739007765 p.u. and phase angle −0.447832773 rad.

## Machine learning abstract
The expanded study compares Kernel Ridge, Extra Trees, Multilayer Perceptron, Histogram Gradient Boosting and Gaussian Process regressors on the UCI electrical grid stability data. Training-only cross-validation selects Gaussian Process Regression; the lowest observed held-out MAE belongs to Gaussian Process Regression (0.00467094222 s⁻¹). The same test observations and training-mean dummy define benchmark-relative R²_OS; all reported main-table scores are between zero and one in this experiment. Simulated data cannot establish real-world reliability.

## How the two studies are connected
Both studies concern computational analysis of electrical grids. The numerical study calculates a steady-state operating point from physical equations. The machine-learning study estimates a simulated dynamic-stability indicator from features. They answer different questions: the numerical voltage is not an input to the regressors, and numerical convergence is not evidence of dynamic stability.

**Follow the evidence:** read the numerical inputs and residual checks, then the dataset and validation protocol, then the model comparison and diagnostic figures. The [code page](code.html) shows how to reproduce both studies from the included data.

## Project pages
<div class="project-grid">
<a class="project-card" href="numerical.html"><strong>Numerical study</strong><span>AC power flow, solver convergence and independent verification.</span></a>
<a class="project-card" href="model.html"><strong>Dataset and model comparison</strong><span>Five regression models, their errors and diagnostic evidence.</span></a>
<a class="project-card" href="presentation.html"><strong>Presentation</strong><span>Course slides and original walkthrough.</span></a>
<a class="project-card" href="code.html"><strong>Code and reproducibility</strong><span>Run commands, source references and AI-use disclosure.</span></a>
</div>
