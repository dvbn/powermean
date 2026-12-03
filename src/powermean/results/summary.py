"""Render fitted results from their retained reporting records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, cast

from powermean.results import citations
from powermean.results.etable_models import (
    _correction,
    _Provenance,
    _Sample,
    adaptive_variance_text,
    covariance_label,
    covariance_psd_note,
    effect_roles,
    estimator_label,
    parameter_text,
)
from powermean.results.provenance import _powermean_version
from powermean.solve.gppml_variance import (
    VARIANCE_UNIDENTIFIED,
)

if TYPE_CHECKING:
    import pandas as pd

    from powermean.results.provenance import Provenance

WIDTH = 84
RULE = "-" * WIDTH


class _SummarySample(_Sample, Protocol):
    """The input size and retained counts used in the report."""

    @property
    def nobs(self) -> int:
        """Number of input rows."""
        ...


def _iterations(value: object) -> str:
    """Format a known accepted-step count, including an actual zero."""
    if not isinstance(value, int):
        return ""
    return f"{value} iteration" + ("" if value == 1 else "s")


def convergence_text(provenance: Provenance, success: bool) -> str:
    """Read actual solve and stage counts, including work before a final handoff."""
    trace = provenance.trace or {}
    check = provenance.convergence or {}
    stage = provenance.gppml
    linear = provenance.linear or {}
    iterations = _iterations(trace.get("iterations"))
    work = [iterations] if iterations else []
    if provenance.solver == "linear absorbed least squares":
        work = ["least squares by absorption"]
    elif linear.get("driver") is not None:
        work = ["direct least squares"]
    if stage is not None:
        work = []
        pilot = _iterations(stage.get("pilot_iterations"))
        if pilot:
            work.append(f"pilot: {pilot}")
        steps = stage.get("variance_steps")
        if isinstance(steps, int):
            work.append(f"variance: {steps} step" + ("" if steps == 1 else "s"))
        if stage.get("variance_converged") and iterations:
            work.append(f"final: {iterations}")
    variance_failed = stage is not None and not stage.get("variance_converged")
    converged = success or (bool(check.get("accepted")) and not variance_failed)
    if not converged:
        failure = provenance.failure or {}
        reason = stage.get("variance_status") if stage and variance_failed else None
        reason = (
            reason
            or failure.get("reason")
            or failure.get("failure_reason")
            or linear.get("reason")
            or provenance.status
            or trace.get("reason")
        )
        if reason:
            work.append(str(reason).replace("_", " "))
    result = "yes" if converged else "no"
    return result + (f" ({', '.join(work)})" if work else "")


def _estimator_text(provenance: _Provenance) -> str:
    """Show the fitted variance, including adaptive and pilot-only results."""
    stage = cast("Mapping[str, object]", getattr(provenance, "gppml", None) or {})
    name, omega = estimator_label(provenance.estimator, stage)
    if name.startswith("Jochmans "):
        return f"{name.removeprefix('Jochmans ')} exponential regression (ω = 1)"
    variance = cast("Mapping[str, object]", provenance.estimator["variance"])
    order = f"ω = {parameter_text(omega)}"
    if omega == 0:
        return f"{name} ({order})"
    if stage.get("variance_converged"):
        return f"{name} ({order}, {adaptive_variance_text(stage)})"
    if "kappa" in variance:
        return f"{name} ({order}, normalized variance m + κ·m²)"
    label = "Power mean" if name.startswith("τ =") else name
    return f"{label} ({order}, τ = {parameter_text(variance['tau'])})"


def _stage_notes(
    stage: Mapping[str, object],
    covariance: Mapping[str, object] | None,
) -> list[str]:
    """Disclose the variance stage and the actual active shape treatment."""
    lines = []
    shape = (covariance or {}).get(
        "variance_covariance", stage.get("variance_covariance")
    )
    if shape == "estimated_shape":
        approximation = (
            stage.get("variance_covariance_pilot_derivative") == "smooth_power"
        )
        detail = " (smooth pilot derivative)" if approximation else ""
        lines.append(f"Covariance accounts for estimated variance shape{detail}.")
    elif shape == "fixed_shape":
        reason = stage.get("variance_covariance_reason")
        if reason and reason != "adjust_variance=False":
            lines.append(f"Variance adjustment unavailable ({reason}).")
        if covariance is not None and stage.get("variance_converged"):
            lines.append("Covariance treats the variance shape as fixed.")
    return lines


def _covariance_notes(covariance: Mapping[str, object]) -> list[str]:
    """Short explanations for meaningful differences in the reported covariance."""
    lines = []
    diagnostics = cast("tuple[str, ...]", covariance.get("diagnostics") or ())
    adjustment = covariance_psd_note(covariance)
    if adjustment is not None:
        lines.append(adjustment)
    if "covariance.indefinite" in diagnostics:
        lines.append("Reported covariance is indefinite.")
    if covariance.get("saturated") and covariance.get("note"):
        lines.append(str(covariance["note"]))
    if covariance.get("degenerate"):
        lines.append("Standard errors are degenerate at an exact root.")
    convention = covariance.get("convention")
    if convention in ("regression", "fixest", "custom", "none"):
        lines.append(f"Small-sample convention: {convention}.")
    return lines


def _number(value: float, width: int, digits: int = 4) -> str:
    """Keep neighboring columns separated for large ratios and tiny numbers."""
    displayed = f"{value:.{digits}f}"
    if len(displayed) >= width or (value != 0 and float(displayed) == 0):
        displayed = f"{value:.2e}"
    return f"{displayed:>{width}}"


def _table(table: pd.DataFrame, level: float, reference: object) -> list[str]:
    """Format the stored coefficient report, with any original point beside it."""
    statistic = "t" if reference == "t" else "z"
    percent = f"{100 * level:g}% conf. interval"
    names = table["term"].astype(str).tolist()
    width = max(map(len, names)) + 2
    coefficients = ["estimate"]
    headings = [f"{'coef.':>12}"]
    if "uncorrected" in table:
        coefficients.append("uncorrected")
        headings.append(f"{'uncorr.':>12}")
    headings.extend(
        (
            f"{'std. err.':>12}",
            f"{statistic:>11}",
            f"{'P>|' + statistic + '|':>9}",
            f"{'[' + percent + ']':>24}",
        )
    )
    lines = [RULE, " " * width + "".join(headings), RULE]
    columns = [
        *coefficients,
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ]
    values = table[columns].itertuples(index=False, name=None)
    for name, row in zip(names, values, strict=True):
        *points, error, ratio, p_value, low, high = row
        estimates = "".join(_number(point, 12) for point in points)
        lines.append(
            f"{name:<{width}}{estimates}{_number(error, 12)}"
            f"{_number(ratio, 11, 2)}{p_value:>9.3f}"
            f"{_number(low, 12)}{_number(high, 12)}"
        )
    lines.append(RULE)
    return lines


def _coefficient_lines(
    table: pd.DataFrame | None,
    beta: pd.Series[float] | None,
    level: float,
    reference: object,
) -> list[str]:
    """Report slope inference, an available point alone, or its absence."""
    if table is not None:
        if table.empty:
            return ["Effects-only fit. No slope coefficients to report."]
        return _table(table, level, table.attrs.get("reference", reference))
    if beta is None or beta.empty:
        return ["No estimates available."]
    width = max(len(str(term)) for term in beta.index) + 2
    point = [f"{term!s:<{width}}{_number(value, 12)}" for term, value in beta.items()]
    return [
        RULE,
        f"{'':<{width}}{'coef.':>12}    (inference unavailable)",
        RULE,
        *point,
        RULE,
    ]


def render(
    provenance: _Provenance,
    sample: _SummarySample,
    table: pd.DataFrame | None,
    level: float,
    *,
    outcome: str,
    convergence: str,
    beta: pd.Series[float] | None = None,
    notes: tuple[str, ...] = (),
) -> str:
    """Render one compact layout using the active reporting view."""
    covariance = provenance.covariance or {}
    stage = getattr(provenance, "gppml", None)
    sample_record = getattr(provenance, "sample", {})
    correction_record = getattr(provenance, "options", {}).get("bias_correction", {})
    correction = _correction("", provenance)
    if correction == "BBP":
        correction += f" ({correction_record['method']})"
    elif not correction and correction_record:
        requested = correction_record["method"]
        label = "WZ" if requested == "wz" else f"BBP ({requested})"
        correction = f"{label} unavailable"
    title = "Power-mean regression"
    version = _powermean_version()
    version_text = f"powermean {version}" if version else "powermean"
    lines = [f"{title:<{WIDTH - len(version_text)}}{version_text}"]
    roles = effect_roles(provenance.estimator)
    estimator = _estimator_text(provenance)
    if stage is not None and stage.get("variance_status") == VARIANCE_UNIDENTIFIED:
        if provenance.status == VARIANCE_UNIDENTIFIED:
            estimator = (
                "G-PPML (variance unidentified, no final estimates)"
                f" · pilot {estimator}"
            )
        elif table is not None:
            estimator = f"G-PPML pilot (variance unidentified) · {estimator}"
    lines.extend(
        (
            f"Estimator: {estimator}    Outcome: {outcome}",
            "Fixed effects: "
            + (
                ", ".join(f"{block} ({role.lower()})" for block, role in roles.items())
                or "none"
            ),
            f"Bias correction: {correction or 'none'}",
        )
    )
    count, zeros = sample.count, sample.zeros
    scope = ", positive outcomes" if sample_record.get("conditioned") else ""
    zero_share = f" ({100 * zeros / count:.1f}%)" if count else ""
    lines.append(
        f"Observations: {count:,} of {sample.nobs:,} input rows{scope}    "
        f"Zeros: {zeros:,}{zero_share}"
    )
    if sample_record.get("weight_kind") is not None:
        kind, column = sample_record["weight_kind"], sample_record["weights_column"]
        lines.append(f"Weights: {kind} ({column})")
    errors = covariance_label(covariance)[0] if covariance else "Unavailable"
    if covariance.get("saturated"):
        errors += " (unavailable)"
    lines.extend((f"Std. errors: {errors}", f"Converged: {convergence}"))
    details = []
    if stage is not None:
        details.extend(_stage_notes(stage, provenance.covariance))
    if correction_record.get("status") == "applied":
        details.append("Inference is evaluated at the uncorrected fit.")
        if roles:
            details.append(
                "Predictions use the reported slopes. "
                "fixef() reports the uncorrected effects."
            )
    lines.extend(_coefficient_lines(table, beta, level, covariance.get("reference")))
    details.extend(_covariance_notes(covariance))
    lines.extend(f"Note: {line}" for line in (*details, *notes))
    lines.append(citations.method_citation(ref.key for ref in provenance.references))
    return "\n".join(lines)
