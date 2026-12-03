"""``outcome_table``: outcomes by arm and unadjusted proportional differences.

For each outcome and order ``omega``, show the mean of the transformed outcome
by arm on all observations and on positive observations. For each arm ``a`` other
than the control ``0``, also show the unadjusted proportional difference,

    theta_omega = (M_omega(a) / M_omega(0))^(1/omega) - 1,
    theta_0     = exp(mean of log Y in arm a - mean of log Y in arm 0) - 1,

where ``M_omega(d)`` is the mean of ``Y^omega`` in arm ``d``,

with its confidence interval.  No solver is involved: a model saturated in the arms
fits each arm's power moment exactly whatever the working variance, so
``theta_omega`` equals the effect of ``pm.fit("y ~ C(treat)", omega=omega)``.

Inference.  Row ``i`` of arm ``d`` contributes ``(Z_i - M(d)) / (omega n_d M(d))`` to
the log ratio (with the sign of its arm), and contributions are summed within
clusters when ``cluster`` is given.  The variance is the sum of squared
contributions times the factor of the ``ssc`` preset, counted on all the rows and
arms that the order uses, as for the saturated fit; the interval transforms the
endpoints of the interval of the log ratio, ``exp(l -/+ q se) - 1``.

Orders at or below zero need positive outcomes. When an outcome has zeros they
require ``positive_only=True``, with estimates shown in the positive panel.
Headings give each arm's counts and zero share.

The symbols ``theta_N``, ``theta_L``, ``theta_H`` and ``theta_omega`` name the
unadjusted proportional difference in means, geometric means, harmonic means and power
means of order ``omega``.  Whether a difference is a causal effect depends on the
design.
"""

from __future__ import annotations

import math
from itertools import groupby
from typing import NamedTuple, Unpack

import numpy as np

from powermean.describe import common, frame, numeric
from powermean.describe.frame import Arms, Context, FloatArray, Variable
from powermean.describe.options import (
    OUTCOME_KEYWORDS,
    TableKeywords,
    TableOptions,
    collect,
    refuse,
)
from powermean.errors import SampleError, SpecificationError
from powermean.results import tables
from powermean.results.tables import Cell, Row, Table

_DIFFERENCE = ("estimate", "conf_low", "conf_high", "log_ratio", "std_error")
_DASH = tables.text("-")


class _Panel(NamedTuple):
    """The arm partitions and inference convention for one outcome's support."""

    partitions: tuple[frame.IntArray, ...]
    factor: float
    reference: numeric.Reference


class _ArmMoment(NamedTuple):
    """The scalar moment and grouped score totals, after releasing the row vector."""

    center: float
    log_relative: float
    mean: float
    scores: dict[int, float]


def order_text(omega: float) -> str:
    """``omega`` as printed: an integer without a fraction."""
    return str(int(omega)) if omega == int(omega) else repr(omega)


def target_symbol(omega: float) -> str:
    """The symbol of the proportional difference at order ``omega``."""
    named = {1.0: "theta_N", 0.0: "theta_L", -1.0: "theta_H"}
    return named.get(omega, f"theta_{order_text(omega)}")


def target_label(omega: float) -> str:
    """The printed label of the unadjusted difference at order ``omega``."""
    means = {1.0: "means", 0.0: "geometric means", -1.0: "harmonic means"}
    kind = means.get(omega, f"power means of order {order_text(omega)}")
    return f"Proportional difference in {kind}, unadjusted ({target_symbol(omega)})"


def _mean_label(omega: float) -> str:
    if omega == 0:
        return "mean(log(y))"
    if omega == 1:
        return "mean(y)"
    return f"mean(y^{order_text(omega)})"


def _transformed(log_ratio: float, *, unavailable: bool = False) -> float:
    """Refuse range loss rather than confuse it with a structural zero."""
    if math.isnan(log_ratio):
        return math.nan
    if log_ratio < math.log(np.finfo(float).tiny) or log_ratio > math.log(
        np.finfo(float).max
    ):
        if unavailable:
            return math.nan
        raise refuse("outcomes", "numerical range", "a representable power-mean ratio")
    return math.expm1(log_ratio)


def _contrast(moment: _ArmMoment, control: _ArmMoment, omega: float) -> float:
    """Difference centers before combining the scaled moment corrections."""
    if omega == 0:
        return moment.center - control.center
    return (moment.center - control.center) + (
        moment.log_relative - control.log_relative
    ) / omega


def _inference(
    scores: dict[int, float],
    control: dict[int, float],
    factor: float,
    reference: numeric.Reference,
    log_ratio: float,
    options: TableOptions,
    *,
    supplemental: bool,
) -> dict[str, float]:
    """Merge sparse cluster totals (or independent row scores) once per contrast."""
    result = {
        "estimate": _transformed(log_ratio),
        "log_ratio": log_ratio,
        "std_error": math.nan,
        "conf_low": math.nan,
        "conf_high": math.nan,
    }
    if not math.isfinite(factor) or not math.isfinite(log_ratio):
        return result
    keys = scores.keys() | control.keys()
    differences = (scores.get(k, 0.0) - control.get(k, 0.0) for k in keys)
    # The standard error can be representable even when its square is not.
    se = math.sqrt(factor) * math.hypot(*differences)
    if not math.isfinite(se):
        raise refuse("outcomes", "numerical range", "a representable standard error")
    result["std_error"] = se
    if se > 0:
        half = numeric.critical_value(options.level, reference) * se
        result.update(
            conf_low=_transformed(log_ratio - half, unavailable=supplemental),
            conf_high=_transformed(log_ratio + half, unavailable=supplemental),
        )
    return result


def _panel(
    positions: frame.IntArray,
    partitions: tuple[frame.IntArray, ...],
    context: Context,
    options: TableOptions,
) -> _Panel:
    """Prepare the row, arm and cluster counts once per distinct support."""
    k = sum(bool(arm.size) for arm in partitions)
    n = positions.size
    clusters = context.clusters
    g = len(np.unique(clusters[positions])) if clusters is not None else 0
    factor, reference = numeric.convention(options.ssc, numeric.Counts(n, g, k, k))
    if clusters is not None and g < 2:
        factor = math.nan
    if reference.kind == "t" and reference.df <= 0:
        factor = math.nan
    return _Panel(partitions, factor, reference)


def _moment_mean(moment: numeric.LogMoment, omega: float, n: int) -> float:
    """Recover the transformed mean from the moment used for the contrast."""
    if not n:
        return math.nan
    if omega == 0:
        return moment.log_moment
    if math.isnan(moment.center):
        return 0.0  # A nonempty arm with only zeros at a positive order.
    try:
        value = math.exp(omega * moment.center + moment.log_relative)
    except OverflowError:
        return math.nan
    return value if math.isfinite(value) and value > 0 else math.nan


def _arm_moment(
    y: FloatArray,
    chosen: frame.IntArray,
    omega: float,
    context: Context,
    *,
    supplemental: bool,
) -> _ArmMoment:
    """Calculate one arm's transformed moment and reduce its row scores."""
    weights = None if context.weights is None else context.weights[chosen]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
            moment = numeric.log_power_moment(y[chosen], omega, weights)
    except (FloatingPointError, OverflowError, ValueError) as error:
        if supplemental:
            return _ArmMoment(math.nan, math.nan, math.nan, {})
        raise refuse(
            "outcomes", "numerical range", "representable power moments and scores"
        ) from error
    keys = chosen if context.clusters is None else context.clusters[chosen]
    totals: dict[int, float] = {}
    for key, value in zip(keys, moment.influence, strict=True):
        totals[int(key)] = totals.get(int(key), 0.0) + float(value)
    return _ArmMoment(
        moment.center,
        moment.log_relative,
        _moment_mean(moment, omega, chosen.size),
        totals,
    )


def _order_differences(
    y: FloatArray,
    panel: _Panel,
    omega: float,
    context: Context,
    options: TableOptions,
    *,
    supplemental: bool = False,
    shared: dict[int, _ArmMoment | None] | None = None,
) -> tuple[dict[str, float], tuple[float, ...]]:
    """Reuse arm moments for display and reduce each arm's row scores once."""
    arms = context.arms
    assert arms is not None
    partitions, factor, reference = panel
    moments: list[_ArmMoment] = []
    for chosen in partitions:
        key = id(chosen)
        if shared is not None and (saved := shared.get(key)) is not None:
            moments.append(saved)
            continue
        found = _arm_moment(y, chosen, omega, context, supplemental=supplemental)
        moments.append(found)
        if shared is not None and key in shared:
            shared[key] = found
    result: dict[str, float] = {}
    for d in range(1, len(arms.levels)):
        missing = dict.fromkeys(_DIFFERENCE, math.nan)
        if partitions[0].size and partitions[d].size:
            control, moment = moments[0], moments[d]
            if math.isfinite(control.center) and math.isfinite(moment.center):
                log_ratio = _contrast(moment, control, omega)
                try:
                    missing = _inference(
                        moment.scores,
                        control.scores,
                        factor,
                        reference,
                        log_ratio,
                        options,
                        supplemental=supplemental,
                    )
                except SpecificationError:
                    if not supplemental:
                        raise
            elif math.isfinite(control.center) and moment.mean == 0 and omega > 0:
                missing["estimate"] = -1.0
        result.update(
            {f"{key}[{arms.labels[d]}]": value for key, value in missing.items()}
        )
    return result, tuple(arm.mean for arm in moments)


def _arm_statistics(
    y: FloatArray, all_rows: _Panel, positive: _Panel, context: Context
) -> dict[str, float]:
    """Pre-order descriptive support is independent of positive-only moments."""
    arms = context.arms
    assert arms is not None
    record: dict[str, float] = {}
    for d, (chosen, positives) in enumerate(
        zip(all_rows.partitions, positive.partitions, strict=True)
    ):
        weights = None if context.weights is None else context.weights[chosen]
        outcomes = y[chosen]
        mean = numeric.mean(outcomes, weights)
        if chosen.size and chosen.size == positives.size:
            share, positive_mean = 0.0, mean
        else:
            share, positive_mean = numeric.share_and_positive_mean(outcomes, weights)
        level = arms.labels[d]
        record.update(
            {
                f"n[{level}]": float(chosen.size),
                f"n_positive[{level}]": float(positives.size),
                f"zeros[{level}]": share,
                f"mean[{level}]": mean,
                f"mean_positive[{level}]": positive_mean,
            }
        )
    return record


def _records(
    name: str,
    y: FloatArray,
    positions: frame.IntArray,
    context: Context,
    options: TableOptions,
) -> list[dict[str, object]]:
    """One record per requested order, with shared local descriptive support."""
    rows = positions[~np.isnan(y[positions])]
    negative = int((y[rows] < 0).sum())
    if negative:
        raise SampleError("sample.negative_outcome", {"count": negative})
    arms = context.arms
    assert arms is not None
    local = frame._group_rows(
        arms.codes[rows], np.ones(rows.size, dtype=np.bool_), len(arms.levels)
    )
    partitions = tuple(rows[arm] for arm in local)
    all_rows = _panel(rows, partitions, context, options)
    is_positive = y[rows] > 0
    positive_rows = rows[is_positive]
    zeros = rows.size - positive_rows.size
    positive = all_rows
    if zeros:
        positive_partitions = []
        for chosen, arm in zip(partitions, local, strict=True):
            keep = is_positive[arm]
            positive_partitions.append(chosen if keep.all() else chosen[keep])
        positive = _panel(
            positive_rows,
            tuple(positive_partitions),
            context,
            options,
        )
    described = _arm_statistics(y, all_rows, positive, context)
    records: list[dict[str, object]] = []
    for omega in options.orders:
        conditioned = omega <= 0 and zeros > 0
        if conditioned and not options.positive_only:
            raise SampleError(
                "sample.zero_outcome_at_order", {"count": zeros, "omega": omega}
            )
        if conditioned:
            positive_differences, positive_means = _order_differences(
                y, positive, omega, context, options
            )
            all_differences = dict.fromkeys(positive_differences, math.nan)
            all_means = (math.nan,) * len(arms.levels)
        else:
            # Only identical arm supports can share moment and score calculations.
            shared = {
                id(arm): None
                for arm, other in zip(partitions, positive.partitions, strict=True)
                if positive is not all_rows and arm is other
            }
            all_differences, all_means = _order_differences(
                y, all_rows, omega, context, options, shared=shared
            )
            if positive is all_rows:
                positive_differences, positive_means = all_differences, all_means
            else:
                positive_differences, positive_means = _order_differences(
                    y,
                    positive,
                    omega,
                    context,
                    options,
                    supplemental=True,
                    shared=shared,
                )
        records.append(
            {
                "outcome": name,
                "order": omega,
                "rows": "positive" if conditioned else "all",
                **described,
                **(positive_differences if conditioned else all_differences),
                **{f"all_{key}": value for key, value in all_differences.items()},
                **{
                    f"positive_{key}": value
                    for key, value in positive_differences.items()
                },
                **{
                    f"all_mean[{level}]": val
                    for level, val in zip(arms.labels, all_means, strict=True)
                },
                **{
                    f"positive_mean[{level}]": val
                    for level, val in zip(arms.labels, positive_means, strict=True)
                },
            }
        )
    return records


def _panel_columns(arms: Arms, level: float) -> list[tuple[str, str]]:
    """Compact headings shared by both panels."""
    columns = [(f"mean[{label}]", f"({label})") for label in arms.labels]
    for d, label in enumerate(arms.labels[1:], start=1):
        suffix = common.treated_suffix(arms, d)
        columns.append((f"estimate[{label}]", "% diff." + suffix))
        columns.append((f"conf_low[{label}]", f"[{100 * level:g}% CI]" + suffix))
    return columns


def _cell(prefix: str, name: str, record: dict[str, object], digits: int) -> Cell:
    value = common.real(record, f"{prefix}_{name}")
    statistic, _, rest = name.partition("[")
    if statistic == "estimate":
        cell = tables.percent(value)
    elif statistic == "conf_low":
        high = common.real(record, f"{prefix}_conf_high[{rest}")
        cell = tables.bracketed(tables.percent(value), tables.percent(high))
    else:
        cell = tables.number(value, digits)
    return cell if cell.text else _DASH


def _row(record: dict[str, object], columns: list[tuple[str, str]], digits: int) -> Row:
    label = tables.text(_mean_label(common.real(record, "order")))
    cells = tuple(
        _cell(prefix, name, record, digits)
        for prefix in ("all", "positive")
        for name, _ in columns
    )
    return Row((label, *cells))


def _arm_heading(record: dict[str, object], arms: Arms) -> str:
    parts = []
    for d, label in enumerate(arms.labels):
        count = tables.integer(common.real(record, f"n[{label}]")).text
        share = tables.percent(common.real(record, f"zeros[{label}]")).text
        zeros = f", {share} zeros" if share else ""
        parts.append(f"{arms.text(d)} (N = {count}{zeros})")
    return "; ".join(parts)


def _notes(context: Context, options: TableOptions, zeros: bool) -> tuple[str, ...]:
    notes = [
        "Arm columns show means of the transformed outcome. A dash marks an "
        "unavailable value.",
        "% diff. is the unadjusted proportional power-mean difference "
        "(m1/m0)^(1/w) - 1, or exp(m1 - m0) - 1 at w = 0. Intervals transform "
        "the endpoints of the log-ratio interval.",
        common.covariance_note(options),
    ]
    if zeros:
        notes.append("Positive-only contrasts condition on Y > 0 in each arm.")
    if context.weights is not None:
        notes.append("Zero shares use the supplied weights.")
    return (*notes, *context.notes)


def _all_records(
    found: tuple[Variable, ...], context: Context, options: TableOptions
) -> list[dict[str, object]]:
    """All outcome-by-order records across subgroups."""
    records: list[dict[str, object]] = []
    for heading, positions in context.groups:
        for outcome in found:
            for record in _records(
                outcome.name, outcome.values, positions, context, options
            ):
                records.append({"by": heading, **record})
    return records


def outcome_table(
    data: object,
    outcomes: object,
    treatment: object,
    **options: Unpack[TableKeywords],
) -> Table:
    """Outcomes by treatment arm and unadjusted proportional differences.

    Parameters
    ----------
    data : pandas.DataFrame
        The data, read and never modified.
    outcomes : str or sequence of str
        The outcome columns, nonnegative.
    treatment : str
        The treatment column, with two or more values.
    **options : TableKeywords
        ``orders`` (mean orders; default ``(1,)``), ``control``, ``bins``,
        ``cluster``, ``weights``, ``ssc``, ``positive_only``, ``level`` (default
        0.95), ``by``, ``sample``, ``labels`` and ``digits`` (default 2); see
        :mod:`powermean.describe.options`.

    Returns
    -------
    Table
        One row per outcome and order (module docstring).  ``to_frame()`` is
        indexed by ``outcome`` and ``order`` with the column ``rows`` (``"all"`` or
        ``"positive"``), for each arm ``d`` the columns ``n[d]``, ``zeros[d]``,
        ``mean[d]`` and ``mean_positive[d]`` and, for each arm ``a`` other than the
        control, ``estimate[a]`` (the proportional difference, a proportion),
        ``conf_low[a]``, ``conf_high[a]``, ``log_ratio[a]`` and ``std_error[a]``
        (of the log ratio). These contrast fields describe the support selected by
        ``rows``. Columns ``all_mean[d]`` and ``positive_mean[d]`` are the two
        displayed transformed means. The ``all_`` and ``positive_`` prefixes
        also identify the panel-specific contrast fields. ``n_positive[d]`` is
        the positive row count. Unavailable numeric entries are NaN.

    Raises
    ------
    SpecificationError
        An unknown keyword, a value outside its domain, an absent column, an
        outcome that is not numeric.
    SampleError
        A negative outcome (``sample.negative_outcome``); zeros at an order at or
        below zero without ``positive_only=True``
        (``sample.zero_outcome_at_order``); a negative weight; fewer than two arms.
    """
    if outcomes is None:
        raise refuse("outcomes", outcomes, "a column name or a sequence of them")
    resolved = collect(options, "outcome_table", OUTCOME_KEYWORDS, digits=2)
    context = frame.context(data, resolved, treatment)
    arms = context.arms
    assert arms is not None
    found = frame.variables(context.frame, outcomes, resolved, argument="outcomes")
    records = _all_records(found, context, resolved)
    columns = _panel_columns(arms, resolved.level)
    subtitle = ""
    sections: list[tuple[Row, ...]] = []
    single = len(found) == len(context.groups) == 1
    for (by, name), matched in groupby(records, key=lambda r: (r["by"], r["outcome"])):
        entries = list(matched)
        label = tables.label_of(str(name), resolved.labels)
        heading = " · ".join(
            part for part in (str(by), label, _arm_heading(entries[0], arms)) if part
        )
        rows = [_row(record, columns, resolved.digits) for record in entries]
        if single:
            subtitle = heading
        else:
            rows.insert(0, tables.group_row(heading))
        sections.append(tuple(rows))
    zeros = any(
        record[f"n[{label}]"] != record[f"n_positive[{label}]"]
        for record in records
        for label in arms.labels
    )
    headings = tuple(tables.text(h) for _, h in columns)
    attrs = {
        "treatment": arms.name,
        "arms": list(arms.levels),
        "control": arms.levels[0],
        "level": resolved.level,
        "labels": {order: target_label(order) for order in resolved.orders},
    }
    return Table(
        title="Outcome table",
        subtitle=subtitle,
        columns=(tables.EMPTY, *headings, *headings),
        column_groups=(
            (tables.EMPTY, 1),
            (tables.text("All observations"), len(columns)),
            (tables.text("Positive only (Y > 0)"), len(columns)),
        ),
        sections=tuple(sections),
        notes=_notes(context, resolved, zeros),
        align=("l", *("r",) * (2 * len(columns))),
        frame=common.assemble(records, ["outcome", "order"], attrs),
    )
