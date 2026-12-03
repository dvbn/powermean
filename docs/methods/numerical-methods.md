# Choose a solver and read its assessment

The mean model specifies the target and the working variance specifies the
estimating equation. The solver computes a point satisfying that equation.
For instance, the default solver in the gravity example computes joint
PPML with three absorbed blocks.

## Which calculation runs?

Nonlinear calls default to Newton. Joint and cancelled FE fits use their
corresponding Newton procedures, with the profiled organization as the
default. Order zero uses least squares on the log outcome. Keep solver
settings separate from the order, working variance and cancellation choice.

For nonzero order and a power `tau` outside `[1, 2]`, joint and no-FE
calls compute a selected root. Unless you supply `start`, the procedure
starts from a converged fit of the nearest convex family member on the same
sample. The available root need not be unique, and some combinations have
narrower existence results. Cancellation uses its own starting rules.
If continuation runs, earlier accepted stages supply starting values. The
reported result and its certification always use the requested `tau`.
[Power-variance range](../reference/options.md#full-family-scope-and-the-current-entry-restriction)

## What the convergence assessment checks

By default, a fit requires the solver's convergence rule, fresh checks of the
original equations and one unapplied Newton correction at the returned point.
The correction's original-row index RMS must meet the primary `tol`; an
unresolved or large correction refuses the fit. The requested inference runs
after these checks. Inspect `provenance.convergence` for the measured values,
units and bounds. A failed required check does not start another root search.

With `certification="full"`, the `certificate` assesses the point with diagnostics appropriate
to the equation, which can include score residuals, index corrections and
fixed-effect equations. Inspect the status if the achieved tolerance
differs from the request. When the assessment fails, inference is withheld.
Use `on_failure="return"` to inspect the returned state.
Under full certification, for automatically initialized profiled joint fits above power 2 with robust
covariance and no PSD adjustment, a terminal runaway can end at a confirmed
fixed-effect equation failure. When the coefficient check is marked
`unreached`, the fit reports the convergence failure directly and produces
no covariance diagnostics at that point.
[Solver options](../reference/solver-options.md) · [Troubleshooting](../help/troubleshooting.md)

The exact-score completion of Benatia et al. (2026) returns to the original estimating equation
after solving approximations. Under the conditions in its numerical
argument, the remaining numerical error is negligible at the statistical
scale. A numerical assessment at one sample shows how well that point
solves the equation. Establishing a valid population interpretation requires
the assumptions of the chosen model and estimator. [Benatia et al. (2026), §4 and Supplemental Appendix S2](../references.md)

## IOLS: an optional no-FE solver

Iterated ordinary least squares uses shifted-log approximations and repeated
least-squares steps to compute a specified power-score equation. The shifts
scale with the outcome and fitted mean. A fixed shift before one log
regression solves a different problem. Powermean offers `solver="iols"`
for no-FE fits with positive order, a power `tau` in `[1, 2]`, an intercept,
at least one other regressor and more observations than coefficients. The
route excludes NB2, weights, offsets, exposure and a supplied start.

The [prepared-fit example](../examples/reuse-a-fit.md) solves one equation
by both Newton and IOLS. IOLS can use a compiled loop or a NumPy implementation.
The result records the implementation. To inspect or request one, see
[IOLS installation](../iols_installation.md) and [IOLS controls](../reference/iols_options.md).

## IOLS with joint fixed effects

Use `solver="iols"` to select IOLS on a joint unweighted fixed-effect fit
with a fixed power or NB2 working variance. For example, a PPML fit with
two additive fixed effects and observation-level robust inference uses

```python
fit = pm.fit("y ~ x | firm + year", data, omega=1, tau=1,
             solver="iols", bread="expected", vcov="robust")
```

The joint FE route uses its own absorption and stopping checks. See
[joint FE IOLS controls](../reference/solver-options.md#joint-fe-iols).

<!-- guide-navigation:start -->
[Previous: Fit options](../reference/options.md) · [Guide index](../README.md) · [Next: Solver options](../reference/solver-options.md)
<!-- guide-navigation:end -->
