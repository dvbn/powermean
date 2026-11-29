"""HC, signed CGM and explicit CGM2 cluster covariance of influence rows.

If beta_hat-beta_0 is approximately n^{-1} sum_i phi_i, these functions estimate its
covariance, not the covariance multiplied by n.  No independence or moment-validity
assumption is inferred from the supplied labels.  ``design/04_inference_and_effects.md``
Sections 2 and 2.1 describe the robust estimator, one-way clustering, and the two
multiway forms: the signed inclusion-exclusion of Cameron, Gelbach and Miller
(``"cgm"``) and the sum of the one-way components (``"cgm2"``, the ``"ddg"`` of the
design).

These are the primitives of the source with their own conventions: ``HC0`` and ``HC1``
with an explicit residual count, and the cluster corrections ``"none"``,
``"component"`` and ``"min"``.  They are not the convention of the package, whose
first milestone exposes only the robust and one-way estimators with the factors of the
``"stata"`` preset (:mod:`powermean.inference.convention`).  Multiway clustering, the
other presets and the adjustment of an indefinite signed estimate are exposed at M1;
nothing here clips, floors or repairs an estimate, and an indefinite or singular one is
returned with its diagnostics and a :class:`CovarianceWarning`, which is not the
package's ``NumericalWarning`` of secondary convergence.

Port of ``inference/covariance.py`` of pyiols (source S6 of
``design/06_reuse_map.md``).  The records, functions, names, checks, messages,
diagnostics, warnings and arithmetic are those of the source, with two deliberate
changes, each recorded in ``PROVENANCE.md``, Section 10:

1. Decision D40: cluster labels arrive as integer codes prepared by the interface
   layer, which no longer imports pandas.  ``clusters`` is a NumPy array of integer
   codes, one-dimensional for one dimension or two-dimensional with one column per
   dimension, or a mapping from names to such one-dimensional arrays; each is aligned
   with the influence rows by position.  The pandas preparation of the source (its
   index alignment, ``observation_index``, missing-label test and factorization) is
   replaced by :func:`_codes`: an array of another dtype, a negative code (the marker
   of a missing label in factorized codes) or a misaligned array is refused, nothing is
   parsed, coerced or reordered, and the codes of each dimension are numbered in order
   of first appearance, as ``pandas.factorize(sort=False)`` numbers labels.  Every
   later step, the intersection keys of ``numpy.unique`` included, is that of the
   source, so that codes that relabel the source's labels one to one give its estimate
   bit for bit.
2. Decision D54: :func:`_result` forms the symmetric part of the covariance with
   :func:`powermean.inference.numeric.symmetric_part`, each entry rounded once,
   instead of ``cov/2 + cov.T/2``, which rounded a representable subnormal covariance
   to zero (rows ``[[2**-536], [0]]``: an HC0 variance of ``2**-1074``, reported as
   zero with zero-covariance diagnostics).  Where halving each entry is exact, as for
   every entry of at least ``2**-1021`` in absolute value, the two are identical bit
   for bit; below that bound they can differ on a normal entry too, whose half rounds
   (``0x1.0000000000001p-1022``).  Aggregation, formulas, factors, diagnostics and a
   genuine zero covariance are unchanged.

The records are frozen without generated equality (``eq=False``), whose comparison of
arrays the source's records could not perform.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from powermean.inference.covariance_range import (
    ExactCovariance,
    ScoreMap,
    exact_cluster_gram,
    gram_risk,
    map_at_risk,
    recover_hc,
    reporting_boundary,
)
from powermean.inference.influence import (
    gmm_influence_map,
    influence_values,
    moment_influence_map,
)
from powermean.inference.numeric import finite_array, immutable_array, symmetric_part
from powermean.model.order_scale import OrderScale
from powermean.model.variance import FloatArray

CodeArray = NDArray[np.intp]
IntegerArray = NDArray[np.integer[Any]]
Clusters = IntegerArray | Mapping[str, IntegerArray]


class CovarianceWarning(UserWarning):
    """A covariance is singular or indefinite; no numerical repair was made."""


@dataclass(frozen=True, eq=False)
class ClusterComponent:
    """One unsigned covariance component in inclusion-exclusion.

    The final covariance sums ``sign * covariance``. ``factor`` is the
    actual small-sample multiplier, and ``n_clusters`` counts intersections.
    """

    dimensions: tuple[str, ...]
    sign: int
    n_clusters: int
    factor: float
    covariance: FloatArray

    @property
    def exact(self) -> ExactCovariance | None:
        """Wide arithmetic is carried by the ordinary-only subclass."""
        return None


@dataclass(frozen=True, eq=False, kw_only=True)
class _RangedComponent(ClusterComponent):
    wide: ExactCovariance

    @property
    def exact(self) -> ExactCovariance:
        return self.wide


@dataclass(frozen=True, eq=False)
class CovarianceEstimate:
    """Coefficient covariance and transparent normalization diagnostics.

    ``df_resid`` is supplied by the caller, never guessed from the number
    of moment equations. No t-reference degrees of freedom is selected here.
    Indefinite multiway estimates are returned with a warning, not clipped.
    """

    covariance: FloatArray
    method: str
    nobs: int
    df_resid: int | None
    correction: str
    factor: float | None
    components: tuple[ClusterComponent, ...]
    eigenvalues: FloatArray
    rank: int
    diagnostics: tuple[str, ...]

    @property
    def exact(self) -> ExactCovariance | None:
        """Wide arithmetic is carried by the ordinary-only subclass."""
        return None

    @property
    def standard_errors(self) -> FloatArray:
        """The square roots of the variances; a negative variance raises."""
        if self.exact is not None:
            if any(value < 0 for value in self.exact.diagonal()):
                raise ValueError(
                    "negative variance estimates cannot give real standard errors"
                )
            order = OrderScale(0.0, np.ones(len(self.exact.lower)))
            return immutable_array(self.exact.standard_errors(order))
        diagonal = np.diag(self.covariance)
        if np.any(diagonal < 0):
            raise ValueError(
                "negative variance estimates cannot give real standard errors"
            )
        return immutable_array(np.sqrt(diagonal))

    @property
    def is_positive_semidefinite(self) -> bool:
        """Whether no eigenvalue is below minus the tolerance of the rank."""
        return "indefinite_covariance" not in self.diagnostics


@dataclass(frozen=True, eq=False, kw_only=True)
class RangedEstimate(CovarianceEstimate):
    """An ordinary covariance estimate including the wider working entries."""

    wide: ExactCovariance

    @property
    def exact(self) -> ExactCovariance:
        """The wide working covariance of this ordinary estimate."""
        return self.wide


def _rows(influence: ArrayLike) -> FloatArray:
    """Influence rows: real, finite, at least two rows and one column."""
    if np.iscomplexobj(influence):
        raise ValueError("influence must be real-valued")
    values = finite_array(influence, "influence")
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("influence must have at least two rows and one column")
    return values


def _df(value: int | None, nobs: int, *, required: bool) -> int | None:
    """The residual count of a correction: a positive integer at most ``nobs``."""
    if value is None:
        if required:
            raise ValueError("df_resid must be supplied for this correction")
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("df_resid must be a positive integer")
    if not 0 < value <= nobs:
        raise ValueError("df_resid must lie between 1 and the observation count")
    return int(value)


def _result(
    covariance: FloatArray,
    *,
    method: str,
    nobs: int,
    df_resid: int | None,
    correction: str,
    factor: float | None,
    components: tuple[ClusterComponent, ...] = (),
    exact: ExactCovariance | None = None,
) -> CovarianceEstimate:
    """The record of a covariance: symmetric part, eigenvalues, rank, diagnostics."""
    if exact is None:
        # Round each pair once without an eigenvalue repair (D54).
        native = cov = symmetric_part(finite_array(covariance, "covariance"))
        spectrum = eigenvalues = np.linalg.eigvalsh(cov)
    else:
        native = exact.working()
        cov, exponent = exact.diagnostic()
        spectrum = np.linalg.eigvalsh(cov)
        with np.errstate(under="ignore", over="ignore"):
            eigenvalues = np.ldexp(spectrum, exponent)
        lost = (spectrum != 0) & ((eigenvalues == 0) | ~np.isfinite(eigenvalues))
        eigenvalues[lost] = np.nan
    scale = float(np.max(np.abs(spectrum)))
    if not math.isfinite(scale):
        # The spectrum can overflow even when every covariance entry is
        # finite. Compare eigenvalues in a common binary scale for diagnostics
        # and keep the original-unit spectrum, including its small values.
        _, exponent = math.frexp(float(np.max(np.abs(cov))))
        with np.errstate(under="ignore"):
            spectrum = np.asarray(
                np.linalg.eigvalsh(np.ldexp(cov, -exponent)), dtype=np.float64
            )
        scale = float(np.max(np.abs(spectrum)))
    tolerance = np.finfo(float).eps * cov.shape[0] * scale
    rank = int(np.count_nonzero(np.abs(spectrum) > tolerance))
    diagnostics: list[str] = []
    if np.min(spectrum) < -tolerance:
        diagnostics.append("indefinite_covariance")
    if rank < cov.shape[0]:
        diagnostics.append("singular_covariance")
    if not np.any(cov):
        diagnostics.append("zero_covariance")
    negative = (
        np.any(np.diag(cov) < 0)
        if exact is None
        else any(x < 0 for x in exact.diagonal())
    )
    if negative:
        diagnostics.append("negative_diagonal")
    if diagnostics:
        warnings.warn(
            "Covariance diagnostics: "
            + ", ".join(diagnostics)
            + ". No pseudoinverse, zero fallback, or PSD correction was applied.",
            CovarianceWarning,
            stacklevel=3,
        )
    fields = (
        immutable_array(native),
        method,
        nobs,
        df_resid,
        correction,
        factor,
        components,
        immutable_array(eigenvalues),
        rank,
        tuple(diagnostics),
    )
    return (
        CovarianceEstimate(*fields)
        if exact is None
        else RangedEstimate(*fields, wide=exact)
    )


def ordinary_hc_covariance(
    rows: FloatArray,
    *,
    frequencies: FloatArray | None = None,
    multipliers: FloatArray | None = None,
    order: OrderScale | None = None,
    score_map: ScoreMap | None = None,
) -> CovarianceEstimate:
    """Contract already-normalized ordinary influence with its row factors."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        prepared = rows if multipliers is None else np.sqrt(multipliers)[:, None] * rows
        if frequencies is not None:
            prepared = prepared / np.sqrt(frequencies)[:, None]
        covariance = prepared.T @ prepared
    exact = recover_hc(
        rows,
        covariance,
        frequencies=frequencies,
        multipliers=multipliers,
        order=order,
        score_map=score_map,
    )
    return _result(
        covariance,
        method="HC0",
        nobs=max(len(rows), 2),
        df_resid=None,
        correction="HC0",
        factor=1.0,
        exact=exact,
    )


def hc_covariance(
    influence: ArrayLike, *, correction: str = "HC0", df_resid: int | None = None
) -> CovarianceEstimate:
    """Estimate sum_i phi_i phi_i'/n^2, optionally multiplied by n/df_resid.

    ``HC0`` makes no finite-sample adjustment. ``HC1`` requires an explicit
    residual degrees-of-freedom count. Influence rows are not automatically
    centered, matching the usual empirical score sandwich.

    Parameters
    ----------
    influence : array_like
        The rows ``phi_i``, at least two, average-normalized.
    correction : {"HC0", "HC1"}
        The factor one, or ``n/df_resid``.
    df_resid : int, optional
        The residual count of ``HC1``, between 1 and ``n``.

    Returns
    -------
    CovarianceEstimate
        The covariance and its diagnostics.
    """
    values = _rows(influence)
    if correction not in {"HC0", "HC1"}:
        raise ValueError("correction must be 'HC0' or 'HC1'")
    nobs = len(values)
    df = _df(df_resid, nobs, required=correction == "HC1")
    factor = 1.0 if correction == "HC0" else nobs / cast("int", df)
    # Scale before cross-products to avoid unnecessary overflow of n^2 terms.
    scaled = values / nobs
    cov = factor * (scaled.T @ scaled)
    return _result(
        cov,
        method=correction,
        nobs=nobs,
        df_resid=df,
        correction=correction,
        factor=float(factor),
    )


def _codes(name: str, labels: object, nobs: int) -> CodeArray:
    """The integer codes of one dimension, numbered in order of first appearance.

    Decision D40, in place of the source's pandas preparation: ``labels`` must be a
    one-dimensional NumPy array of integers (signed or unsigned, not boolean) with one
    nonnegative code per row; a negative code is the marker of a missing label.  Codes
    0, 1, ... are assigned to the distinct values in the order in which they first
    appear, as ``pandas.factorize(sort=False)`` assigns them to labels; the partition is
    the one supplied, and nothing is coerced or reordered.
    """
    if not isinstance(labels, np.ndarray) or labels.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"cluster dimension {name!r} must be an array of integer codes"
        )
    if labels.ndim != 1 or len(labels) != nobs:
        raise ValueError(f"cluster dimension {name!r} must match the row count")
    if np.any(labels < 0):
        raise ValueError(f"cluster dimension {name!r} contains missing labels")
    numbered = _numbered(labels)
    if numbered is not None:
        codes_found, groups = numbered
        if groups < 2:
            raise ValueError(
                f"cluster dimension {name!r} must contain at least two clusters"
            )
        return codes_found
    unique, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    if len(unique) < 2:
        raise ValueError(
            f"cluster dimension {name!r} must contain at least two clusters"
        )
    order = np.empty(len(unique), dtype=np.intp)
    order[np.argsort(first)] = np.arange(len(unique), dtype=np.intp)
    codes: CodeArray = order[inverse.reshape(-1)]
    return codes


def _numbered(labels: np.ndarray) -> tuple[CodeArray, int] | None:
    """The labels as codes, and their number, when they number values by appearance.

    That holds when the first label is ``0`` and every label is at most one more than
    the largest before it: the distinct values are then ``0, ..., G - 1``, each first
    appearing after the one below it, so the numbering of :func:`_codes` maps every
    label to itself and ``G`` is the largest label plus one.  ``None`` for any other
    vector, an empty one included, which :func:`_codes` numbers by sorting.
    """
    if not labels.size or labels[0] != 0:
        return None
    running = np.maximum.accumulate(labels)
    if not bool((labels[1:] <= running[:-1] + 1).all()):
        return None
    codes: CodeArray = np.array(labels, dtype=np.intp)
    return codes, int(running[-1]) + 1


def _group_sums(inverse: CodeArray, rows: FloatArray, groups: int) -> FloatArray:
    """The sum of the rows of each group, added in the order of the rows.

    Column by column, ``numpy.bincount`` adds each row's weight to its group's total
    in row order from zero, as ``numpy.add.at`` on a zero matrix does: the same
    additions in the same order, hence the same doubles.
    """
    sums = np.zeros((groups, rows.shape[1]))
    for column in range(rows.shape[1]):
        weights = rows[:, column]
        sums[:, column] = np.bincount(inverse, weights=weights, minlength=groups)
    return sums


def _checked_group_sums(
    inverse: CodeArray, rows: FloatArray, groups: int, largest: float
) -> FloatArray:
    """Replay cluster totals that could have lost relative accuracy."""
    totals = _group_sums(inverse, rows, groups)
    sizes = np.bincount(inverse, minlength=groups)
    # With at most two rows, the single addition already rounds the exact
    # sum. A larger group of k rows has a sequential summation error of at
    # most k*(k-1)*largest*eps on the finite route. Recheck when that error
    # could affect the first 24 relative bits of a total.
    eligible = np.flatnonzero(sizes >= 3)
    size = sizes[eligible].astype(float)
    bound = (largest * 2.0**-28) * size * (size - 1)
    selected = totals[eligible]
    suspect_group, suspect_column = np.nonzero(
        (np.abs(selected) <= bound[:, None]) | ~np.isfinite(selected)
    )
    if not suspect_group.size:
        return totals

    affected = eligible[suspect_group]
    restore = np.zeros(groups, dtype=bool)
    restore[affected] = True
    positions = np.flatnonzero(restore[inverse])
    labels = inverse[positions]
    positions = positions[np.argsort(labels, kind="stable")]
    boundaries = np.concatenate(([0], np.cumsum(np.where(restore, sizes, 0))))
    for group, column in zip(affected, suspect_column, strict=True):
        values = rows[positions[boundaries[group] : boundaries[group + 1]], column]
        total = sum(map(Fraction, values), Fraction(0))
        try:
            totals[group, column] = float(total)
        except OverflowError:
            totals[group, column] = np.inf if total > 0 else -np.inf
    return totals


def _cluster_columns(
    clusters: object, *, nobs: int
) -> tuple[tuple[str, ...], CodeArray]:
    """The names of the dimensions and their codes, one column per dimension (D40)."""
    columns: list[tuple[str, object]]
    if isinstance(clusters, Mapping):
        columns = [(str(name), labels) for name, labels in clusters.items()]
    elif isinstance(clusters, np.ndarray):
        if clusters.ndim == 1:
            columns = [("cluster_0", clusters)]
        elif clusters.ndim == 2:
            columns = [
                (f"cluster_{j}", clusters[:, j]) for j in range(clusters.shape[1])
            ]
        else:
            raise ValueError(
                "clusters must be row-aligned labels or a mapping of dimensions"
            )
    else:
        raise ValueError(
            "clusters must be an array of integer codes or a mapping of dimensions"
        )
    names = tuple(name for name, _ in columns)
    if not names or len(set(names)) != len(names):
        raise ValueError("at least one uniquely named cluster dimension is required")
    coded = [_codes(name, labels, nobs) for name, labels in columns]
    return names, np.column_stack(coded)


def _subset_groups(
    codes: CodeArray, group_counts: tuple[int, ...], subset: tuple[int, ...]
) -> tuple[CodeArray, int]:
    """Return ``(inverse, n_groups)`` for a cluster dimension subset."""
    if len(subset) == 1:
        return codes[:, subset[0]], group_counts[subset[0]]
    capacity = math.prod(group_counts[column] for column in subset)
    if capacity > np.iinfo(np.intp).max:
        unique, inverse = np.unique(codes[:, subset], axis=0, return_inverse=True)
        return inverse, len(unique)

    # Dense nonnegative labels in mixed radix preserve the tuple sort order.
    keys = codes[:, subset[0]].copy()
    for column in subset[1:]:
        keys *= group_counts[column]
        keys += codes[:, column]
    if capacity > len(codes):
        unique, inverse = np.unique(keys, return_inverse=True)
        return inverse, len(unique)

    # Count only when the full key space fits in a row-sized index vector.
    rank = np.bincount(keys, minlength=capacity)
    np.minimum(rank, 1, out=rank)
    np.cumsum(rank, out=rank)
    groups = int(rank[-1])
    rank -= 1
    return rank[keys], groups


def _subset_factor(
    correction: str, groups: int, nobs: int, df: int | None, common_factor: float | None
) -> float:
    """Return the small-sample factor for one cluster subset."""
    if correction == "component":
        return float(groups / (groups - 1) * (nobs - 1) / cast("int", df))
    if correction == "min":
        return float(cast("float", common_factor))
    return 1.0


def cluster_covariance(
    influence: ArrayLike,
    clusters: Clusters,
    *,
    correction: str = "none",
    multiway_method: str = "cgm",
    df_resid: int | None = None,
) -> CovarianceEstimate:
    """One-/multiway covariance with an explicit multiway convention.

    ``multiway_method='cgm'`` (the unchanged default) uses exact signed
    inclusion-exclusion. ``'cgm2'`` sums only the one-way components: no
    intersections are subtracted. This sum is positive semidefinite up to
    numerical rounding, but is a different covariance convention, not an
    eigenvalue repair or a universal finite-sample coverage guarantee.
    Result methods are respectively ``'cluster'`` and ``'cluster_cgm2'``.

    ``clusters`` is an n-row integer-code vector or matrix, or a mapping from
    names to aligned integer-code vectors (decision D40). Codes are aligned with
    the influence rows by position; nothing is reordered.

    For each nonempty subset A of dimensions, aggregate influence rows by
    intersection clusters, form S_A=sum_g phi_g phi_g', and add
    (-1)^(|A|+1) factor_A S_A/n^2. Corrections:

    * ``none``: factor_A=1;
    * ``component``: G_A/(G_A-1)*(n-1)/df_resid;
    * ``min``: min_d G_d/(min_d G_d-1)*(n-1)/df_resid for every A.

    The latter two require explicit df_resid. These optional corrections
    are conventions, not exact finite-sample unbiasedness or t-distribution
    claims. Cluster-robust validity requires adequate independent clusters
    in every relevant dimension. The work grows as 2**D-1 for D dimensions.

    Parameters
    ----------
    influence : array_like
        The rows ``phi_i``, at least two, average-normalized.
    clusters : array or mapping
        The integer codes of the dimensions, aligned with the rows.
    correction : {"none", "component", "min"}
        The convention of the factors.
    multiway_method : {"cgm", "cgm2"}
        Signed inclusion-exclusion, or the sum of the one-way components.
    df_resid : int, optional
        The residual count of the corrections ``"component"`` and ``"min"``.

    Returns
    -------
    CovarianceEstimate
        The covariance, its components and its diagnostics.
    """
    return _cluster_covariance(
        influence, clusters, correction, multiway_method, df_resid, ordinary=False
    )


def ordinary_cluster_covariance(
    influence: FloatArray,
    clusters: Clusters,
    *,
    multiway_method: str = "cgm",
    multiplier: Callable[[int], float] | None = None,
    order: OrderScale | None = None,
    score_map: ScoreMap | None = None,
) -> CovarianceEstimate:
    """Contract ordinary influence and check cancellation with the applied factors."""
    return _cluster_covariance(
        influence,
        clusters,
        "none",
        multiway_method,
        None,
        ordinary=True,
        multiplier=multiplier,
        order=order,
        score_map=score_map,
    )


def _cluster_covariance(  # noqa: PLR0913
    influence: ArrayLike,
    clusters: Clusters,
    correction: str,
    multiway_method: str,
    df_resid: int | None,
    *,
    ordinary: bool,
    multiplier: Callable[[int], float] | None = None,
    order: OrderScale | None = None,
    score_map: ScoreMap | None = None,
) -> CovarianceEstimate:
    replayed = ordinary and score_map is not None
    values = _replayed_rows(influence) if replayed else _rows(influence)
    if not isinstance(multiway_method, str) or multiway_method not in {"cgm", "cgm2"}:
        raise ValueError("multiway_method must be 'cgm' or 'cgm2'")
    if correction not in {"none", "component", "min"}:
        raise ValueError("cluster correction must be 'none', 'component', or 'min'")
    nobs = len(values)
    df = _df(df_resid, nobs, required=correction != "none")
    names, codes = _cluster_columns(clusters, nobs=nobs)
    # Each column numbers its clusters 0, ..., G - 1, every code present (_codes).
    group_counts = tuple(map(int, codes.max(axis=0) + 1))
    if replayed and not np.isfinite(values).all():
        assert score_map is not None
        return _overflowed_cluster(
            score_map, codes, names, group_counts, multiway_method, nobs
        )
    min_groups = min(group_counts)
    # df is an integer whenever a correction is requested: _df refused None.
    common_factor = (
        min_groups / (min_groups - 1) * (nobs - 1) / cast("int", df)
        if correction == "min"
        else None
    )
    components: list[ClusterComponent] = []
    covariance = np.zeros((values.shape[1], values.shape[1]))
    scaled = values if ordinary else values / nobs
    largest = float(max(np.max(scaled), -np.min(scaled))) if ordinary else 0.0
    maximum_size = len(names) if multiway_method == "cgm" else 1
    replay = suspect_map = False
    for size in range(1, maximum_size + 1):
        sign = 1 if size % 2 else -1
        for subset in combinations(range(len(names)), size):
            inverse, groups = _subset_groups(codes, group_counts, subset)
            sums = (
                _checked_group_sums(inverse, scaled, groups, largest)
                if largest
                else _group_sums(inverse, scaled, groups)
            )
            factor = _subset_factor(correction, groups, nobs, df, common_factor)
            exceptions = (
                np.errstate(over="ignore", invalid="ignore", under="ignore")
                if ordinary
                else nullcontext()
            )
            with exceptions:
                component = float(factor) * (sums.T @ sums)
                covariance += sign * component
            if ordinary and not replay:
                replay, map_candidate = gram_risk(sums, component)
                suspect_map = suspect_map or map_candidate
            components.append(
                ClusterComponent(
                    tuple(names[j] for j in subset),
                    sign,
                    groups,
                    float(factor),
                    immutable_array(component),
                )
            )
    exact = None
    if ordinary:
        replay = (
            replay
            or _unstable_combination(components, multiplier)
            or reporting_boundary(covariance, order)
        )
        if replay or (suspect_map and map_at_risk(score_map, scaled)):
            rows, action = (scaled, None) if score_map is None else score_map
            components, exact = _exact_cluster_components(
                rows,
                codes,
                names,
                group_counts,
                components,
                action,
            )
    return _result(
        covariance,
        method="cluster" if multiway_method == "cgm" else "cluster_cgm2",
        nobs=nobs,
        df_resid=df,
        correction=correction,
        factor=1.0 if correction == "none" else common_factor,
        components=tuple(components),
        exact=exact,
    )


def _replayed_rows(influence: ArrayLike) -> FloatArray:
    """Ordinary influence rows that an exact score-map replay may need to replace.

    The shape checks of :func:`_rows`; a non-finite mapped entry is kept, since the
    caller then contracts the original scores and map exactly.
    """
    if np.iscomplexobj(influence):
        raise ValueError("influence must be real-valued")
    values: FloatArray = np.asarray(influence, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("influence must have at least two rows and one column")
    return values


def _overflowed_cluster(  # noqa: PLR0917
    score_map: ScoreMap,
    codes: CodeArray,
    names: tuple[str, ...],
    group_counts: tuple[int, ...],
    multiway_method: str,
    nobs: int,
) -> CovarianceEstimate:
    """The raw ordinary estimate when a mapped row overflows its working units.

    Every component is contracted exactly from the original scores and mapped by
    the action before rounding (factors off), as the replay of a suspect sum.
    """
    maximum_size = len(names) if multiway_method == "cgm" else 1
    size_k = score_map[1].shape[0]
    placeholders: list[ClusterComponent] = []
    for size in range(1, maximum_size + 1):
        for subset in combinations(range(len(names)), size):
            _, groups = _subset_groups(codes, group_counts, subset)
            placeholders.append(
                ClusterComponent(
                    tuple(names[j] for j in subset),
                    1 if size % 2 else -1,
                    groups,
                    1.0,
                    immutable_array(np.zeros((size_k, size_k))),
                )
            )
    scores, action = score_map
    components, exact = _exact_cluster_components(
        scores, codes, names, group_counts, placeholders, action
    )
    return _result(
        exact.working(),
        method="cluster" if multiway_method == "cgm" else "cluster_cgm2",
        nobs=nobs,
        df_resid=None,
        correction="none",
        factor=1.0,
        components=tuple(components),
        exact=exact,
    )


def _unstable_combination(
    components: list[ClusterComponent],
    multiplier: Callable[[int], float] | None,
) -> bool:
    """Test the raw and applied sums before accepting a rounded signed remainder."""
    if len(components) == 1 and multiplier is None:
        return False
    # A small remainder relative to the terms can lose the meaningful bits
    # even when all of the individual components are finite and normal.
    factors = (None,) if multiplier is None else (None, multiplier)
    for factor in factors:
        total = np.zeros_like(components[0].covariance)
        magnitude = np.zeros_like(total)
        with np.errstate(over="ignore", invalid="ignore"):
            for part in components:
                weight = 1.0 if factor is None else factor(part.n_clusters)
                weighted = weight * part.covariance
                total += part.sign * weighted
                magnitude += np.abs(weighted)
        if not np.isfinite(total).all() or np.any(
            (magnitude > 0) & (np.abs(total) <= 2.0**-24 * magnitude)
        ):
            return True
    return False


def _exact_cluster_components(  # noqa: PLR0917
    rows: FloatArray,
    codes: CodeArray,
    names: tuple[str, ...],
    group_counts: tuple[int, ...],
    components: list[ClusterComponent],
    action: FloatArray | None = None,
) -> tuple[list[ClusterComponent], ExactCovariance]:
    """Replay the original rows and return the signed primitive before SSC."""
    parts: list[ClusterComponent] = []
    exact = []
    for part in components:
        subset = tuple(names.index(name) for name in part.dimensions)
        inverse, _ = _subset_groups(codes, group_counts, subset)
        gram = exact_cluster_gram(rows, inverse)
        if action is not None:
            gram = gram.mapped(action)
        parts.append(
            _RangedComponent(
                part.dimensions,
                part.sign,
                part.n_clusters,
                part.factor,
                immutable_array(gram.working()),
                wide=gram,
            )
        )
        exact.append((gram, Fraction(part.sign)))
    return parts, ExactCovariance.combine(exact)


def sandwich_covariance(
    contributions: ArrayLike,
    jacobian: ArrayLike,
    *,
    weight: ArrayLike | None = None,
    covariance_type: str = "HC0",
    clusters: Clusters | None = None,
    df_resid: int | None = None,
    cluster_correction: str = "none",
) -> CovarianceEstimate:
    """Build a just-identified or frozen-weight GMM sandwich from score rows.

    jacobian is the actual derivative of the AVERAGE moment. Contributions
    are individual, unscaled moment rows. Supplying weight selects the GMM
    map, including in exact identification. For a projected-i2SLS equation,
    explicitly compose projected_influence_map with influence_values and one
    of the covariance functions instead.

    Parameters
    ----------
    contributions : array_like
        The individual moment rows, unscaled.
    jacobian : array_like
        The derivative of the average moment.
    weight : array_like, optional
        The frozen GMM weight; the moment map without it.
    covariance_type : {"HC0", "HC1", "cluster"}
        The estimator.
    clusters : array or mapping, optional
        The integer codes of the cluster dimensions, aligned with the rows.
    df_resid : int, optional
        The residual count of ``HC1`` and of the cluster corrections.
    cluster_correction : {"none", "component", "min"}
        The cluster correction.

    Returns
    -------
    CovarianceEstimate
        The covariance and its diagnostics.
    """
    if covariance_type not in {"HC0", "HC1", "cluster"}:
        raise ValueError("covariance_type must be 'HC0', 'HC1', or 'cluster'")
    if covariance_type != "cluster" and (
        clusters is not None or cluster_correction != "none"
    ):
        raise ValueError("cluster labels/corrections require covariance_type='cluster'")
    linear_map = (
        moment_influence_map(jacobian)
        if weight is None
        else gmm_influence_map(jacobian, weight)
    )
    values = influence_values(contributions, linear_map)
    if covariance_type == "cluster":
        if clusters is None:
            raise ValueError("cluster covariance requires explicit cluster labels")
        return cluster_covariance(
            values, clusters, correction=cluster_correction, df_resid=df_resid
        )
    return hc_covariance(values, correction=covariance_type, df_resid=df_resid)
