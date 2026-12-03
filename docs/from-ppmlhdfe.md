# Compare Powermean with ppmlhdfe

Use the [gravity panel](get-started.md) for a direct translation of the
specification. Start by matching the rows and mean equation, then match
the inference convention.

## Match the gravity equation

```python
fit = pm.fit(
    "trade ~ 0 + agreement | pair + exporter^year + importer^year",
    trade, omega=1, tau=1, cluster="pair",
)
```

With the same columns loaded in Stata, the corresponding syntax is

```stata
ppmlhdfe trade agreement, absorb(pair exporter#year importer#year) vce(cluster pair)
```

After `|` in Powermean, `exporter^year` names the exporter-year group,
corresponding to the interaction in Stata's `absorb()`.
Cluster on the directed pair. In other designs, use
`offset="log_duration"` or `exposure="duration"` to enter a known scale,
when the formulation supports it. [ppmlhdfe syntax](https://scorreia.com/help/ppmlhdfe.html)

## Match a fixed power in gppmlhdfe

At order one, compare a joint `pm.fit(..., omega=1, tau=1.5)` with
`gppmlhdfe` using `lambda(1.5)`, the same absorbed blocks and a matched
inference convention. At nonzero orders other than one, pass the working
response $Y^\omega$ to Stata. Multiply the log offset by $\omega$ or raise the
exposure to $\omega$. Convert Stata's slopes and covariance to
Powermean's reported scale by dividing by $\omega$ and $\omega^2$,
respectively. Divide standard errors by $|\omega|$.

`pm.GPPML()` estimates the power from a pilot before fitting the final
mean. A `gppmlhdfe` call at a supplied `lambda()` compares the last
stage only. The full power comparison also matches the pilot and
variance-moment fit. For a cancelled or mixed adaptive fit, form the
working means using the pilot's arithmetic cancelled scale and the
uncorrected pilot index on those rows. Public `predict()` uses its own
fitted-variance calibration. Validate the NB2 moment stage separately
from a fixed-dispersion mean fit.
[Adaptive working variance](methods/model.md#estimate-the-working-variance-with-g-ppml) ·
[Stata G-PPML commands](https://github.com/ekwonomist/gppml)

## Check the sample and uncertainty

Check used rows, singleton and separated observations, excluded regressors,
offsets and weights. The fixed-effect interface uses unit
observation multipliers. Compare coefficients and fitted values at the
same numerical accuracy. For uncertainty, also match the cluster
classification, treatment of absorbed degrees of freedom, small-sample
factor and reference distribution. Match the observed or expected bread
as well. Ordinary and joint fixed-effect covariance requests support
`bread="expected"` within their documented domains.
[Powermean conventions](reference/options.md#small-sample-conventions) ·
[Bread and covariance options](reference/options.md#fit-and-inference-arguments)

Coefficient correction and WZ covariance adjustment are additional
requests with their own domains. Use the same adjustment, or compare the
uncorrected PPML fits. [WZ options](methods/bias-correction.md)

When comparing elapsed time, include the same work in each timer.
Capturing a formula and sample, solving, assessing the numerical point
and computing uncertainty all take time. Compare first fits with first
fits and prepared fits with prepared fits. [Validation](validation.md)

<!-- guide-navigation:start -->
[Previous: Gravity pair covariance](methods/covariance-refinements.md) · [Guide index](README.md) · [Next: Run the examples](examples/README.md)
<!-- guide-navigation:end -->
