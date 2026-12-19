---
layout: default
title: "Nonlinear AC power flow"
---

# Nonlinear AC power flow

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

## Problem and equations
A lossless two-bus AC network is considered separately from the delayed-control dataset. The unknowns are receiving-end angle δ and voltage V. P and Q are signed net injections. Per-unit quantities are dimensionless.

`F1 = EV sin(δ)/X − P`

`F2 = (V² − EV cos(δ))/X − Q`

The analytical Jacobian is obtained by differentiating with respect to δ and V:

`J = [[EV cos(δ)/X, E sin(δ)/X], [EV sin(δ)/X, (2V − E cos(δ))/X]]`

Newton solves `J Δx = −F` at each iteration. Broyden starts from the same Jacobian and applies `B_new = B + (y − Bs)sᵀ/(sᵀs)` where s is the step and y is the change in residual. The stopping criterion is the infinity norm of the residual.

## Inputs
| Quantity | Value |
|---|---|
| source_voltage_pu | 1 |
| line_reactance_pu | 0.4 |
| net_active_power_pu | -0.8 |
| net_reactive_power_pu | -0.3 |
| initial_angle_rad | 0 |
| initial_voltage_pu | 1 |
| tolerance_pu | 1e-10 |
| iteration_limit_count | 100 |

## Newton–Raphson
| Quantity | Value |
|---|---|
| voltage_pu | 0.739007765 |
| angle_rad | -0.447832773 |
| angle_deg | -25.6589278 |
| iterations_count | 6 |
| residual_pu | 9.99200722e-16 |
| voltage_check_abs_pu | 1.44328993e-15 |
| angle_check_abs_rad | 1.55431223e-15 |

## Broyden
| Quantity | Value |
|---|---|
| voltage_pu | 0.739007765 |
| angle_rad | -0.447832773 |
| angle_deg | -25.6589278 |
| iterations_count | 9 |
| residual_pu | 3.03340686e-12 |
| voltage_check_abs_pu | 4.42113013e-12 |
| angle_check_abs_rad | 4.17482715e-12 |

## Independent verification
Eliminate the angle with u = V² and solve `(u−XQ)²+(XP)²−E²u=0` on the high-voltage branch using Brent's method.

| Quantity | Value |
|---|---|
| voltage_pu | 0.739007765 |
| angle_rad | -0.447832773 |
| angle_deg | -25.6589278 |
| residual_pu | 1.11022302e-16 |

![Residual convergence](figures/convergence.png)

*Figure: Newton-Raphson reduces the residual faster than Broyden in this experiment. Both methods satisfy the convergence tolerance.*


Newton uses fewer iterations in this particular experiment; Broyden updates its Jacobian approximation rather than recomputing it. Convergence does not prove dynamic stability. Both methods are local solvers and the initial guess matters.

## Finite-difference Jacobian check
The analytical Jacobian is verified using centered finite differences: J[:,j] = (F(x+h*e_j)-F(x-h*e_j))/(2*h).

| Quantity | Value |
|---|---|
| Angle perturbation (rad) | 1e-06 |
| Voltage perturbation (p.u.) | 1e-06 |

### Initial guess
| Quantity | Value |
|---|---|
| max_angle_column_error_pu_per_rad | 1.63780101e-11 |
| max_voltage_column_error_pu_per_pu | 7.18891613e-11 |

### Verified solution
| Quantity | Value |
|---|---|
| max_angle_column_error_pu_per_rad | 1.44407375e-10 |
| max_voltage_column_error_pu_per_pu | 1.6957924e-10 |

## Iteration history
| Iteration (count) | Newton residual (p.u.) | Broyden residual (p.u.) |
|---|---:|---:|
| 0 | 0.8 | 0.8 |
| 1 | 0.14768208 | 0.14768208 |
| 2 | 0.0270650752 | 0.0646067136 |
| 3 | 0.00286698294 | 0.0144168669 |
| 4 | 4.78239389e-05 | 0.00321731484 |
| 5 | 1.30321983e-08 | 0.000166456289 |
| 6 | 9.99200722e-16 | 9.2417102e-07 |
| 7 | N/A | 9.47166251e-08 |
| 8 | N/A | 1.98906738e-08 |
| 9 | N/A | 3.03340686e-12 |

## Physical interpretation
The receiving-end voltage is below the source voltage, indicating a substantial voltage drop. The negative phase angle indicates that the receiving-end voltage lags the source voltage. The model assumes a lossless line and constant power demand; it does not establish dynamic stability.
