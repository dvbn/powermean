# Correct coefficient bias from estimated effects

With many firms and a fixed number of years, [cancelling firms](cancellation.md)
can leave a fixed number of year effects. In gravity, the number of
exporter-year and importer-year effects grows with the number of countries,
even after cancelling pairs. Their estimation can shift the distribution
of the slope by an amount comparable to its standard error. The growing-dimension result of Benatia et al. (2026) describes a leading bias of order $d/n$ when the
number of retained coefficients $d$ is at most of order $\sqrt n$ under its
information and moment conditions. A coefficient correction estimates and
subtracts that leading bias. It is an explicit analysis choice.
[Benatia et al. (2026), §5.2, Theorem 2 and Appendix C.2](../references.md)

<a id="bbp-after-cancelling-independent-short-groups"></a>
<a id="bias-correction--bbp-after-cancelling-independent-short-groups"></a>

## Correction after cancelling independent short groups

Use `bias_correction="short_group"` when the cancelled histories are the
independent sampling units under the conditions of Benatia et al. (2026). The calculation uses
their scores and derivatives at the uncorrected solution. It accounts for
the association between each history's score and derivative and for the
curvature of the total score. In the fixed-year firm example the retained
dimension is fixed, so a leading bias correction is unnecessary for a centered first-order limit. This call illustrates how to request it and
report the change.

```python
corrected = pm.fit(
    firm_formula, firms, cancel="firm", bias_correction="short_group", **common
)
print(corrected.summary())
```

```text
powermean
====================================================================================
GPML (omega = 1, tau = 2)
Fixed effects: firm (cancelled), year (estimated)
Observations: 384 of 384 input rows (none dropped)
Status: converged; certified: False
Coverage: unique_root (BBP prop:fe-fixed-design)
Solver convergence rule met; original equations re-evaluated; one more Newton step checked; full certification not requested
BBP-corrected reported coefficients; first-order inference at the uncorrected estimating root.
   uncorrected      bias  estimate
0    -0.311998 -0.001029  -0.31097
------------------------------------------------------------------------------------
                    coef.   std. err.        z    P>|z|    [95% conf. interval]
------------------------------------------------------------------------------------
price_index       -0.3110      0.0428    -7.27    0.000     -0.3948     -0.2272
------------------------------------------------------------------------------------
Note: SEs cluster on `firm` (BBP Prop. 7); vcov='robust' is observation-level.
```

The reported coefficient is the uncorrected coefficient minus estimated
bias. The standard error here is the first-order firm sandwich evaluated
at the uncorrected root. In the covered growing-dimension gravity argument,
Benatia et al. (2026) assume independent pair histories and dense support, such as complete
off-diagonal pairs. A working variance other than PPML requires its own
cancelled equation and the corresponding conditional moment.

## Correction with cell dependence

Use `bias_correction="cell"` for eligible joint, cancelled and mixed fits.
Choose sampling labels based on which observations can share residual
shocks, conditional on the complete design and fixed effects. The
cancellation group identifies a nuisance scale in the estimating equation.
The sampling labels determine the pairs used in both C.5 contractions.

The first fit below declares conditional row independence. The second
declares that rows can share shocks within a survey cluster. For two
sampling dimensions, pass `cluster=["origin", "destination"]`. Two rows
are paired if either label matches, and pairs in both dimensions enter
once. A single interaction label `cluster="origin^destination"` instead
pairs rows only when both labels match.

```python
independent = pm.fit(formula, data, bias_correction="cell")
clustered = pm.fit(
    formula, data, bias_correction="cell", cluster="survey_cluster"
)
print(clustered.sample.nobs)
print(clustered.vcov("cell_raw").attrs["sampling_labels"])
```

The default covariance is the raw C.5 covariance used by the correction at
the uncorrected root. A common small-sample factor can scale the reported
covariance, and separately requested inference can supply its own view.
`with_vcov("cell_raw")` recovers the raw view with the same corrected
coefficients. A negative diagonal of the raw covariance yields a missing
standard error.

The paper's cell result imposes dependence, information and moment
conditions, including bounded degree for the cell dependence graph. For
the feasible cancelled version it also requires growth of the cancellation
groups sufficient for uniform recovery of their scales. The number of
sampling clusters, the number of neighbors per row, and cancellation
group size are separate quantities. Software acceptance and a particular
finite group size do not establish those asymptotic conditions. The bias
adjustment estimates a leading term and can increase realized error in an
individual sample.
[Benatia et al. (2026), equations (5.5)–(5.7) and Appendix C.2](../references.md)

## WZ for three-way PPML gravity

Weidner and Zylkin (2021) show that three-way PPML is consistent with a fixed number
of years under their assumptions. Estimating exporter-year and importer-year
effects can still shift the slope distribution and distort pair-clustered
standard errors. The published analytical slope and covariance adjustments
target those two sources of error.

Martin Weidner and Thomas Zylkin (2021). *Bias and consistency in three-way
gravity models*. Journal of International Economics 132, 103513. The
coefficient correction follows §3.4.2 and the expansion in Proposition 3.
[Published paper](https://doi.org/10.1016/j.jinteco.2021.103513)

Continue with `trade` and `formula` from the [gravity walkthrough](../get-started.md).
Here the explicit covariance request keeps the ordinary pair sandwich
while you inspect the coefficient adjustment.

```python
wz_slope = pm.fit(
    formula,
    trade,
    omega=1,
    tau=1,
    cancel=None,
    bias_correction="wz",
    vcov={"cluster": "pair", "adjustment": "none"},
)
print(wz_slope.tidy()[["uncorrected", "bias", "estimate", "std_error"]])
```

`tidy()` gives the uncorrected slope, estimated bias and corrected slope.
Intervals and coefficient contrasts use the corrected point with covariance
evaluated at the original root. For prediction Powermean holds the reported
slopes fixed and recovers the combined index where needed. `fixef()`
continues to report the individual effects from the original root. The
correction works on unweighted built-in PPML with the three specified blocks,
observed bread and the covered sample and normalization. See the
[exact WZ requirements](../reference/experimental-fixed-effects.md#coefficient-corrections)
before using it on a different panel.

[Covariance refinements](covariance-refinements.md) runs the separate WZ
covariance request. These adjustments address leading terms under their
respective assumptions. The single draw above illustrates the output.

<!-- guide-navigation:start -->
[Previous: Difference out two blocks](jochmans.md) · [Guide index](../README.md) · [Next: Gravity pair covariance](covariance-refinements.md)
<!-- guide-navigation:end -->
