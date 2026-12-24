---
layout: default
title: "Nonlinear AC power flow"
---

# Nonlinear AC power flow

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

<div class="jump-links"><strong>On this page</strong><a href="#problem-and-equations">Problem and equations</a><a href="#solver-comparison">Solver comparison</a><a href="#newtonraphson">Newton–Raphson</a><a href="#broyden">Broyden</a><a href="#independent-verification">Independent verification</a><a href="#iteration-history">Iteration history</a></div>

## Problem and equations
A source bus with voltage E∠0 supplies a constant-power receiving bus V∠δ through a lossless line of reactance X. **Question:** Find V and δ that satisfy the specified active and reactive power injections. This is a steady-state power-flow calculation, separate from the machine-learning dataset's dynamic stability simulations.

**Notation:** E and V are voltage magnitudes; X is line reactance; P and Q are specified net active and reactive power injections. A negative injection represents consumption. Per-unit (p.u.) values are dimensionless ratios to base quantities; no absolute voltage in volts or power in watts is inferred because the base values are not specified.

`F1 = EV sin(δ)/X − P`

`F2 = (V² − EV cos(δ))/X − Q`

Here F1 and F2 are calculated minus specified power injections. The solution requires both mismatches to approach zero. The state vector is x = (δ, V); the residual vector is F = (F1, F2).

The analytical Jacobian, differentiated with respect to the state variables, is:

| Residual | Partial derivative w.r.t. δ | Partial derivative w.r.t. V |
|---|---|---|
| F1 | EV cos(δ)/X | E sin(δ)/X |
| F2 | EV sin(δ)/X | (2V − E cos(δ))/X |

**Newton–Raphson:** Compute the current Jacobian J, solve J Δx = −F, and set x_new = x + Δx. Repeat until convergence.

**Broyden:** Start with the same analytical Jacobian, then solve B Δx = −F. Update its approximation using `B_new = B + (y − Bs)sᵀ/(sᵀs)`, where s = Δx and y = F(x + s) − F(x). This avoids recalculating the complete Jacobian at each step.

**Stopping rule:** max(|F1|, |F2|) ≤ tolerance (p.u.). The iteration count records updates after the initial guess, not the number of residual evaluations.

## Inputs

| Quantity | Value |
|---|---:|
| Source voltage E (p.u.) | 1 |
| Line reactance X (p.u.) | 0.4 |
| Specified active power P (p.u.) | −0.8 |
| Specified reactive power Q (p.u.) | −0.3 |
| Initial phase angle (rad) | 0 |
| Initial voltage (p.u.) | 1 |
| Convergence tolerance (p.u.) | 1 × 10⁻¹⁰ |
| Iteration limit (count) | 100 |

## Solver comparison

| Result | Newton–Raphson | Broyden |
|---|---:|---:|
| Receiving voltage (p.u.) | 0.739007765 | 0.739007765 |
| Phase angle (°) | −25.6589278 | −25.6589278 |
| Iterations (count) | 6 | 9 |
| Final residual (p.u.) | 9.99200722 × 10⁻¹⁶ | 3.03340686 × 10⁻¹² |
| Absolute voltage difference vs. Brent (p.u.) | 1.44328993 × 10⁻¹⁵ | 4.42113013 × 10⁻¹² |

Both methods satisfy the same residual tolerance and agree with Brent’s independent result. Newton requires fewer iterations and reaches a smaller final residual in this experiment. Execution time was not measured, so this does not establish faster wall-clock performance.

## Newton–Raphson

| Quantity | Value |
|---|---:|
| Receiving voltage (p.u.) | 0.739007765 |
| Phase angle (rad) | −0.447832773 |
| Phase angle (°) | −25.6589278 |
| Iterations (count) | 6 |
| Final residual (p.u.) | 9.99200722 × 10⁻¹⁶ |
| Absolute voltage difference vs. Brent (p.u.) | 1.44328993 × 10⁻¹⁵ |
| Absolute angle difference vs. Brent (rad) | 1.55431223 × 10⁻¹⁵ |

## Broyden

| Quantity | Value |
|---|---:|
| Receiving voltage (p.u.) | 0.739007765 |
| Phase angle (rad) | −0.447832773 |
| Phase angle (°) | −25.6589278 |
| Iterations (count) | 9 |
| Final residual (p.u.) | 3.03340686 × 10⁻¹² |
| Absolute voltage difference vs. Brent (p.u.) | 4.42113013 × 10⁻¹² |
| Absolute angle difference vs. Brent (rad) | 4.17482715 × 10⁻¹² |

## Independent verification
Rearrange the equations to obtain EV sin(δ) = XP and EV cos(δ) = V² − XQ. Squaring and adding eliminates δ. With u = V², solve `(u−XQ)²+(XP)²−E²u=0` on the high-voltage branch using the bracketed scalar Brent solver, independently of the two-variable Jacobian iteration.

Recover V = √u and δ = atan2(XP, u − XQ), then substitute them into the original residual equations. The absolute angle and voltage differences from this check are reported in each solver table; agreeing on a root does not prove that it is unique or dynamically stable.

| Quantity | Value |
|---|---:|
| Receiving voltage (p.u.) | 0.739007765 |
| Phase angle (rad) | −0.447832773 |
| Phase angle (°) | −25.6589278 |
| Final residual (p.u.) | 1.11022302 × 10⁻¹⁶ |

![Residual convergence](figures/convergence.png)

*Figure: Newton-Raphson reduces the residual faster than Broyden in this experiment. Both methods satisfy the convergence tolerance.*


Newton uses fewer iterations in this particular experiment; Broyden updates its Jacobian approximation rather than recomputing it. Convergence does not prove dynamic stability. Both methods are local solvers and the initial guess matters.

## Finite-difference Jacobian check
The analytical Jacobian is verified using centered finite differences: J[:,j] = (F(x+h*e_j)-F(x-h*e_j))/(2*h).

| Quantity | Value |
|---|---:|
| Angle perturbation (rad) | 1 × 10⁻⁶ |
| Voltage perturbation (p.u.) | 1 × 10⁻⁶ |

### Initial guess

| Quantity | Value |
|---|---:|
| Maximum angle-column error (p.u./rad) | 1.63780101 × 10⁻¹¹ |
| Maximum voltage-column error (p.u./p.u.) | 7.18891613 × 10⁻¹¹ |

### Verified solution

| Quantity | Value |
|---|---:|
| Maximum angle-column error (p.u./rad) | 1.44407375 × 10⁻¹⁰ |
| Maximum voltage-column error (p.u./p.u.) | 1.6957924 × 10⁻¹⁰ |

## Iteration history

| Iteration (count) | Newton residual (p.u.) | Broyden residual (p.u.) |
|---|---:|---:|
| 0 | 0.8 | 0.8 |
| 1 | 0.14768208 | 0.14768208 |
| 2 | 0.0270650752 | 0.0646067136 |
| 3 | 0.00286698294 | 0.0144168669 |
| 4 | 4.78239389 × 10⁻⁵ | 0.00321731484 |
| 5 | 1.30321983 × 10⁻⁸ | 0.000166456289 |
| 6 | 9.99200722 × 10⁻¹⁶ | 9.2417102 × 10⁻⁷ |
| 7 | N/A | 9.47166251 × 10⁻⁸ |
| 8 | N/A | 1.98906738 × 10⁻⁸ |
| 9 | N/A | 3.03340686 × 10⁻¹² |

## Physical interpretation
The receiving-end voltage is below the source voltage, indicating a substantial voltage drop. The negative phase angle indicates that the receiving-end voltage lags the source voltage. The model assumes a lossless line and constant power demand; it does not establish dynamic stability.
