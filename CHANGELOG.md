# Changelog

## 0.3.0

- Set `solver="iols"` on an eligible unweighted joint fixed-effect fit with a
  fixed power or NB2 working variance. Newton remains the default.

- Estimate a power working variance with `pm.GPPML()` or an NB2 working
  variance with `pm.GPPML(family="nb2")`. Read pilot and variance
  diagnostics and stage timings in `fit.provenance.gppml`. Read the
  returned fit's status in `fit.provenance.status`.
- Eligible joint G-PPML fits can opt in to variance-estimation uncertainty
  with `adjust_variance=True`. By default, inference holds the fitted
  working variance fixed.
- Effects-only G-PPML can return the fitted pilot with an unidentified
  variance. NB2 variance iterations continue from a nonzero boundary point
  and use Gamma for the final fit when the converged variance is proportional
  to the squared mean.
- Fixed `pm.NB2(0)` uses Poisson score units for convergence and retains the
  requested NB2 variance in the fit record.
- `bias_correction="cell"` uses a common sampling declaration on eligible
  joint, cancelled and mixed fits. Supply one or two named cluster dimensions,
  or omit the label for conditional row independence. The default covariance
  is the matched raw C.5 result, also available via `with_vcov("cell_raw")`.
- When upgrading from 0.2.0, name the cancelled block with `cluster=` if
  it remains the sampling unit for a cell correction. In 0.2.0 it was the
  default without a sampling declaration. The new row-independence default
  can change both corrected coefficients and intervals.
- Eligible joint fixed-effect fits support `bias_correction="short_group"`
  with independent short histories declared through `bias_group`.
- Fixed-effect prediction uses the reported slopes. Nonlinear fits offer an
  original-response calibration through `predict(type="expected_outcome")`
  and reuse compatible fitted or recovered indexes. `"raw_outcome"` is an
  alias. Log-OLS prediction uses the exponentiated linear fit.
- Jochmans predictions with replacement covariates preserve the fitted
  fixed-effect index on the retained rows.
- Formatted Powermean tables and result-frame exports cite Benatia et al.
  (2026). Numeric values and CSV data retain their existing format.
- Reduce repeated work in absorbed fits and post-fit computations by reusing
  compatible intermediate results.

## 0.2.0

- Fixed-effect Newton fits use absorption in the joint and mixed solve.
  For powers outside `[1, 2]`, the joint solver can initialize along a path
  from a Poisson or Gamma fit.
- Fits with zero outcomes use light separation screens by default. Set
  `sample_analysis="exact"` to request the exact analysis. Joint, cancelled
  and mixed fixed-effect fits drop singleton rows by default. Set
  `keep_singletons=True` to retain them at that step.
- Ordinary and joint fixed-effect fits accept expected bread for robust,
  named HC and cluster covariance requests within their supported domains.

- The default covariance of cancelled and mixed fits is unchanged: the cluster
  on the cancelled block, the form BBP's Proposition 7 establishes. The
  summary notes it.
- `vcov="robust"` on a cancelled or mixed fit changed meaning: it is now the
  observation-level covariance of a joint fit, with the joint fit's `N` and
  small-sample factor, where it was the cluster sandwich over the cancelled
  groups. At `tau=1` it equals the joint robust covariance.
- New `CoverageWarning` `coverage.robust_short_groups`: a robust or `"HC0"`
  request on a cancelled or mixed fit whose typical group has fewer than 30
  rows, where the row form understates the variance.
- New `CoverageWarning` `coverage.few_cancelled_groups`: a certified
  cancelled fit whose cancelled block has fewer than 30 groups and more than
  100 rows per group on average.

## 0.1.1

- Predict fitted power means and response residuals for cancelled and two-way
  GMM fits, with ex-post fixed effects available through `predict()` or
  `fixef()`. Fixed-effect fits accept replacement covariates on retained rows.
- Fit Jochmans GMM1 and GMM2 for complete rectangular panels and directed
  dyads using the `estimator=` option of `powermean.fit`. Report slopes, full cell-projection
  covariance, and normal-reference intervals. Select the Stata `twgravity`
  covariance convention with `vcov="stata"`.
- Follow the two-way exponential regression guide and runnable Python example.
- Correct false certification and convergence refusals in cancelled Gamma,
  joint Gamma near the support boundary, and exact-fit cancelled PPML with
  Weidner–Zylkin inference. Improve convex absorbed fits and dense PPML with an
  exposure and frequency weights.
- Improve certification at strict tolerances in profiled interior-power
  fixed-effect fits.
- Stabilize the signed fixed-effect coefficient check when the reported
  standard error is zero. Correct working covariance rank when a finite matrix
  has an eigenvalue beyond float64 range.

## 0.1.0

- Fit power-mean regressions with multiple fixed-effect blocks or cancel
  one block. Report conditional proportional effects and clustered inference.
- Apply short-group, cell, or Weidner–Zylkin corrections in supported designs.
- Use the compiled no-fixed-effects IOLS solver and the fixed-effect basis accelerator.
- Follow the installed examples for gravity, nonlinear difference-in-differences,
  fixed effects, and reporting.
- Install native wheels on Linux, macOS, and Windows for x86-64 and ARM64,
  with CPython 3.12, 3.13, and 3.14. The macOS wheels target macOS 15 or later.

## 0.1.0a1

First no-fixed-effects alpha for source and CI testing.

- Regression models without fixed effects: `fit`, `ppml`, `gpml`, `logols`, and
  `prepare` for several fits on one prepared sample.
- Two solvers: Newton (default) and IOLS (`solver="iols"`), both in pure Python.
  There is no compiled IOLS kernel in this version: `iols_backend="cpp"` is refused.
- Covariances: robust, HC0 to HC5, one-way and multiway clustering, with the
  small-sample conventions of `ssc`.
- After estimation: `tidy`, `summary`, `effect`, `effects`, `contrast`, `lincom`,
  `nlcom`, `test`, `wald`, `predict`, `influence`.
- A formula with fixed effects (a part after `|`) is refused in this version. Fixed
  effects are planned for version 0.1.
