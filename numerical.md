---
layout: default
title: "Nonlinear AC power flow"
---

# Nonlinear AC power flow

[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)

<div class="jump-links"><strong>On this page</strong><a href="#problem-and-equations">Problem and equations</a><a href="#inputs">Inputs</a><a href="#solver-algorithms">Solver algorithms</a><a href="#worked-first-iteration-and-power-check">Worked first iteration</a><a href="#iteration-history">Iteration history</a><a href="#solver-comparison">Solver comparison</a><a href="#newtonraphson">Newton–Raphson</a><a href="#broyden">Broyden</a><a href="#independent-verification">Independent verification</a><a href="#finite-difference-jacobian-check">Jacobian check</a><a href="#physical-interpretation">Physical interpretation</a></div>

## Problem and equations
A source bus with voltage E∠0 supplies a constant-power receiving bus V∠δ through a lossless line of reactance X. **Question:** Find V and δ that satisfy the specified active and reactive power injections. This is a steady-state power-flow calculation, separate from the machine-learning dataset's dynamic stability simulations.

<div class="explain-grid">
<div><strong>Source bus</strong><p>Its voltage magnitude and reference angle are specified.</p></div>
<div><strong>Transmission line</strong><p>Its reactance couples active and reactive power to the voltage state.</p></div>
<div><strong>Receiving bus</strong><p>The power injections are specified; voltage and angle must be solved simultaneously.</p></div>
</div>

### Variables and sign convention

| Symbol | Meaning | Unit |
|---|---|---|
| E | Source voltage magnitude (specified) | p.u. |
| X | Lossless line reactance (specified) | p.u. |
| P, Q | Specified net active and reactive power injections | p.u. |
| V | Receiving-bus voltage magnitude (unknown) | p.u. |
| δ | Receiving-bus phase angle (unknown) | rad |
| F₁, F₂ | Active and reactive power mismatches | p.u. |

Negative injection represents consumption. Per-unit (p.u.) expresses a dimensionless ratio to a base quantity; absolute volts or watts cannot be inferred when the bases are unspecified.

### Governing equations

<div class="equation-block">
  <div class="equation-label">Calculated power injections</div>
  <div class="equation-line">P<sub>calc</sub> = <span class="fraction"><span>EV sin(δ)</span><span>X</span></span></div>
  <div class="equation-line">Q<sub>calc</sub> = <span class="fraction"><span>V² − EV cos(δ)</span><span>X</span></span></div>
  <div class="equation-label">Residual equations to solve</div>
  <div class="equation-line">F₁ = P<sub>calc</sub> − P = 0</div>
  <div class="equation-line">F₂ = Q<sub>calc</sub> − Q = 0</div>
</div>

The state is x = (δ, V)ᵀ and the mismatch vector is F = (F₁, F₂)ᵀ. The goal is to make both residuals sufficiently small.

### Analytical Jacobian

Each entry is a partial derivative of one residual with respect to one state variable.

| Residual | ∂F / ∂δ (p.u./rad) | ∂F / ∂V (p.u./p.u.) |
|---|---|---|
| F₁ | EV cos(δ)/X | E sin(δ)/X |
| F₂ | EV sin(δ)/X | (2V − E cos(δ))/X |

The derivative matrix tells the solver how the residuals change when the angle or voltage changes.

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

## Solver algorithms

Both methods use the same input data, initial state and stopping tolerance. Their difference is how the Jacobian is updated.

### Newton–Raphson procedure

1. Evaluate F(xₖ) and the analytical Jacobian J(xₖ).
2. Solve the linear system for the correction Δxₖ.
3. Add the correction to the state and reevaluate F.
4. Stop when the residual criterion is satisfied; otherwise recompute J and repeat.

<div class="equation-block">
  <div class="equation-label">Newton correction and state update</div>
  <div class="equation-line">J(xₖ) Δxₖ = −F(xₖ)</div>
  <div class="equation-line">xₖ₊₁ = xₖ + Δxₖ</div>
</div>

### Broyden procedure

1. Initialize B using the same analytical Jacobian.
2. Solve B Δxₖ = −F(xₖ), then update x.
3. Let s = Δxₖ and y = F(xₖ₊₁) − F(xₖ).
4. Apply the rank-one update to the approximate Jacobian and repeat if needed.

<div class="equation-block">
  <div class="equation-label">Broyden correction and rank-one update</div>
  <div class="equation-line">Bₖ Δxₖ = −F(xₖ)</div>
  <div class="equation-line">Bₖ₊₁ = Bₖ + <span class="fraction"><span>(y − Bₖs)sᵀ</span><span>sᵀs</span></span></div>
</div>

<div class="callout">
  <strong>Shared stopping rule</strong>
  <div class="equation-line">max(abs(F₁), abs(F₂)) ≤ ε</div>
  <p>ε is the specified tolerance in the input table. Iteration counts are state updates, not residual evaluations.</p>
</div>

## Worked first iteration and power check
Both algorithms start from the same exact Jacobian; therefore they take the same initial correction. The values below are recomputed, not illustrative estimates. In the Jacobian, columns correspond to angle (p.u./rad) and voltage (p.u./p.u.).

<div class="equation-block">
  <div class="equation-label">Insert the initial guess into the residual equations</div>
  <div class="equation-line">F(x₀) = (0.8, 0.3)ᵀ p.u.</div>
  <div class="equation-label">Solve J(x₀) Δx₀ = −F(x₀)</div>
  <div class="equation-line">Δδ = −0.8 / 2.5 = −0.32 rad</div>
  <div class="equation-line">ΔV = −0.3 / 2.5 = −0.12 p.u.</div>
  <div class="equation-label">Add the corrections and evaluate the new residual</div>
  <div class="equation-line">δ = 0 + (−0.32) = −0.32 rad</div>
  <div class="equation-line">V = 1 + (−0.12) = 0.88 p.u.</div>
  <div class="equation-line">max(abs(F₁), abs(F₂)) = 0.14768208 p.u.</div>
</div>

These component-wise divisions apply to the diagonal Jacobian at this specific initial state; subsequent corrections solve the general coupled system.

| Quantity | Value |
|---|---:|
| Initial F1 (p.u.) | 0.8 |
| Initial F2 (p.u.) | 0.3 |
| Initial J, row F1 | 2.5, 0 |
| Initial J, row F2 | 0, 2.5 |
| First angle correction (rad) | −0.32 |
| First voltage correction (p.u.) | −0.12 |
| Updated angle (rad) | −0.32 |
| Updated voltage (p.u.) | 0.88 |
| Residual after first update (p.u.) | 0.14768208 |

After this shared update, Newton recomputes the analytical Jacobian and Broyden uses its rank-one update. That explains why their later residuals differ. Near a regular solution Newton can converge quadratically; Broyden can converge superlinearly under appropriate assumptions. Iteration count alone is not a wall-clock benchmark.

## Iteration history

| Iteration (count) | Newton residual (p.u.) | Broyden residual (p.u.) |
|---|---:|---:|
| 0 | 0.8 | 0.8 |
| 1 | 0.14768208 | 0.14768208 |
| 2 | 0.0270650752 | 0.0646067136 |
| 3 | 0.00286698294 | 0.0144168669 |
| 4 | 4.78239389 × 10⁻⁵ | 0.00321731484 |
| 5 | 1.30321984 × 10⁻⁸ | 0.000166456289 |
| 6 | 9.99200722 × 10⁻¹⁶ | 9.2417102 × 10⁻⁷ |
| 7 | N/A | 9.47166254 × 10⁻⁸ |
| 8 | N/A | 1.98906738 × 10⁻⁸ |
| 9 | N/A | 3.03368441 × 10⁻¹² |

![Residual convergence](figures/convergence.png)

*Figure: Each point is the maximum absolute mismatch from the iteration table. The dashed line is the stopping tolerance; both curves cross it, Newton first. The labels show the count of actual state updates.*

## Solver comparison

| Result | Newton–Raphson | Broyden |
|---|---:|---:|
| Receiving voltage (p.u.) | 0.739007765 | 0.739007765 |
| Phase angle (°) | −25.6589278 | −25.6589278 |
| Iterations (count) | 6 | 9 |
| Final residual (p.u.) | 9.99200722 × 10⁻¹⁶ | 3.03368441 × 10⁻¹² |
| Absolute voltage difference vs. Brent (p.u.) | 1.22124533 × 10⁻¹⁵ | 4.42124115 × 10⁻¹² |

Both methods satisfy the same residual tolerance and agree with Brent’s independent result. Newton requires fewer iterations and reaches a smaller final residual in this experiment. Execution time was not measured, so this does not establish faster wall-clock performance.

## Newton–Raphson

| Quantity | Value |
|---|---:|
| Receiving voltage (p.u.) | 0.739007765 |
| Phase angle (rad) | −0.447832773 |
| Phase angle (°) | −25.6589278 |
| Iterations (count) | 6 |
| Final residual (p.u.) | 9.99200722 × 10⁻¹⁶ |
| Absolute voltage difference vs. Brent (p.u.) | 1.22124533 × 10⁻¹⁵ |
| Absolute angle difference vs. Brent (rad) | 1.38777878 × 10⁻¹⁵ |

## Broyden

| Quantity | Value |
|---|---:|
| Receiving voltage (p.u.) | 0.739007765 |
| Phase angle (rad) | −0.447832773 |
| Phase angle (°) | −25.6589278 |
| Iterations (count) | 9 |
| Final residual (p.u.) | 3.03368441 × 10⁻¹² |
| Absolute voltage difference vs. Brent (p.u.) | 4.42124115 × 10⁻¹² |
| Absolute angle difference vs. Brent (rad) | 4.17488266 × 10⁻¹² |

## Independent verification
The independent Brent verification reduces the two-variable nonlinear system to a scalar equation.

<div class="equation-block">
  <div class="equation-label">Rearrange the power equations</div>
  <div class="equation-line">EV sin(δ) = XP</div>
  <div class="equation-line">EV cos(δ) = V² − XQ</div>
  <div class="equation-label">Square, add, and set u = V²</div>
  <div class="equation-line">(u − XQ)² + (XP)² − E²u = 0</div>
  <div class="equation-label">Recover the state from the high-voltage root</div>
  <div class="equation-line">V = √u</div>
  <div class="equation-line">δ = atan2(XP, u − XQ)</div>
</div>

Brent's bracketed scalar solver finds the high-voltage root independently of the Jacobian iterations. Substitute the recovered voltage and angle into the original residual equations. The absolute angle and voltage differences from this check are reported in each solver table; agreeing on a root does not prove that it is unique or dynamically stable.

| Quantity | Value |
|---|---:|
| Receiving voltage (p.u.) | 0.739007765 |
| Phase angle (rad) | −0.447832773 |
| Phase angle (°) | −25.6589278 |
| Final residual (p.u.) | 1.11022302 × 10⁻¹⁶ |




Newton uses fewer iterations in this particular experiment; Broyden updates its Jacobian approximation rather than recomputing it. Convergence does not prove dynamic stability. Both methods are local solvers and the initial guess matters.

### Independent Brent bracket and substitution
The scalar polynomial is evaluated at both bracket endpoints before the root is recovered. These values verify the high-voltage branch bracket and the final power balance.

| Quantity | Value |
|---|---:|
| Brent lower u (p.u.²) | 0.38 |
| Brent upper u (p.u.²) | 2 |
| Polynomial at lower endpoint (dimensionless) | −0.0276 |
| Polynomial at upper endpoint (dimensionless) | 2.5968 |
| Brent solution u = V² (p.u.²) | 0.546132477 |
| Recovered P (p.u.) | −0.8 |
| Recovered Q (p.u.) | −0.3 |
| Voltage drop from source (p.u.) | 0.260992235 |
| Voltage drop relative to source (%) | 26.0992235 |

The computed P and Q match the specified injections in the input table. The voltage drop is a steady-state consequence of this assumed operating point, not a classification of grid stability.

## Finite-difference Jacobian check
The analytical Jacobian is independently checked by perturbing one state component at a time. Here eⱼ is the coordinate unit vector and h is the perturbation in that component's units.

<div class="equation-block"><div class="equation-label">Centered finite-difference approximation</div><div class="equation-line">J[:, j] ≈ <span class="fraction"><span>F(x + heⱼ) − F(x − heⱼ)</span><span>2h</span></span></div></div>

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
| Maximum angle-column error (p.u./rad) | 8.88962237 × 10⁻¹¹ |
| Maximum voltage-column error (p.u./p.u.) | 1.6957924 × 10⁻¹⁰ |

## Physical interpretation
The receiving-end voltage is below the source voltage, indicating a substantial voltage drop. The negative phase angle indicates that the receiving-end voltage lags the source voltage. The model assumes a lossless line and constant power demand; it does not establish dynamic stability.
