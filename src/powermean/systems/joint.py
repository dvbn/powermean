"""Joint system without effects: moment, Jacobians, criterion and row contributions.

The joint system of ``design/01_statistical_core.md``, Section 5.1, without effects
(``b_i = x_i``), on the transformed problem: an outcome ``z >= 0``, a dense design ``X``
with rows ``x_i'``, coefficients ``gamma``, a transformed offset ``o`` and fixed
nonnegative weights ``a``.  The index is ``q = X gamma + o``; the order layer has
already multiplied the offset by ``omega``, and no order or exposure enters here.  The
row terms ``r``, ``c``, ``w`` and ``l`` are those of :mod:`powermean.model.rows`, and
each weight multiplies the terms of its row once:

    moment                S = X'(a r)          = sum_i a_i r_i x_i
    observed bread        C = X' diag(a c) X   = -dS/dgamma'
    expected information  H = X' diag(a w) X   the conditional expectation of C
    criterion             L = sum_i a_i l_i    dL/dgamma = -S, its Hessian is C
    contributions         X * (a r)[:, None]   row i is a_i r_i x_i'; they sum to S

Signs: the literal Jacobian is ``-C`` (``jacobian``), the expected Jacobian ``-H``
(``expected_jacobian``) and the gradient of the criterion ``-S``.  The curvatures
coincide for every outcome only at ``tau = 1`` and ``kappa = 0``; neither stands in
for the other, and ``C`` is neither floored nor regularized where it is singular or
indefinite (zero rows at ``tau = 2`` have no curvature).  The aggregates are sums,
never divided by the number of rows or by the total weight: a factor common to ``S``
and ``C`` would leave the roots and the Newton step ``C^-1 S`` unchanged, but would
multiply by its square root the scaled score ``||C^(-1/2) S||`` that the certificate
measures where ``C`` is positive definite (``design/02_computation.md``, Section 7).

Weights.  ``a`` enters alike for the three kinds of the design; the kinds differ in
the meat and the counts, which are not formed here.  An evaluation keeps the raw ``r``
and ``a`` so that frequency weights can enter a meat as replicated rows, with
``a_i r_i^2`` and not the square of a contribution
(``design/04_inference_and_effects.md``, Section 2.2).  Rows of zero weight are
validated and keep their position (:class:`SamplingUnits`), but they enter no index,
row or aggregate, so an extreme value there cannot overflow.  No row of positive
weight is left out.

Two paths.  ``criterion`` evaluates the criterion of the rows alone, as a line search
needs; the other methods evaluate the rows, never the criterion.  Either can be
representable where the other is not (:mod:`powermean.model.rows`).  A requested
aggregate that is not representable in float64 raises ``FloatingPointError``: the
weighted row term is formed first, then its products with the design and their sum,
and nothing is rescaled or clipped.

Adaptation of ``moments/mean.py`` of pyiols (source S6 of ``design/06_reuse_map.md``),
``MeanScore``: its methods, the fields of its ``ScoreEvaluation`` and the order of its
products ``X' r``, ``X' (X * c[:, None])`` and ``X * r[:, None]`` are kept.  S6
divides by the number of rows and has no weights and no criterion; here the weight is
inside the row term. For exterior powers, the moment sums the same row products
accurately when terms of opposite sign cancel across rows. The rows
are those of :mod:`powermean.model.rows`, and ``evaluate`` returns the record of
``DESIGN.md``, Section 5.3, not the rows alone (``PROVENANCE.md``, Section 5).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field
from functools import cache, cached_property
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from powermean.model.rows import (
    RowEvaluation,
    _immutable,
    evaluate_criterion,
    evaluate_rows,
    poisson_exposure_rows,
)
from powermean.model.variance import (
    FloatArray,
    NB2Variance,
    PowerVariance,
    _finite_array,
    _finite_result,
    outside_convex,
)

IndexArray = NDArray[np.intp]


# ----------------------------------------------------------------------- the inputs


def _outcome_and_design(
    z: ArrayLike, design: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """A nonnegative vector ``z`` and a matrix with one row per value (as S6)."""
    outcome = _finite_array(z, "z")
    matrix = _finite_array(design, "design")
    if outcome.ndim != 1 or matrix.ndim != 2 or matrix.shape[0] != outcome.size:
        raise ValueError("z must be a vector aligned with the rows of design")
    if not outcome.size or not matrix.shape[1]:
        raise ValueError("z and design must be nonempty, and design must have a column")
    if np.any(outcome < 0):
        raise ValueError("z must be nonnegative")
    return outcome, matrix


def _offset(offset: ArrayLike | None, rows: int) -> FloatArray:
    """The transformed offset ``o``: zero if omitted, a scalar for every row (as S6)."""
    if offset is None:
        return np.zeros(rows)
    shift = _finite_array(offset, "offset")
    if shift.ndim == 0:
        shift = np.full(rows, float(shift))
    if shift.shape != (rows,):
        raise ValueError("offset must be a scalar or a vector aligned with z")
    return shift


def _weights(weights: ArrayLike | None, rows: int) -> FloatArray:
    """The weights ``a``: nonnegative, one per row, not all zero; one if omitted."""
    if weights is None:
        return np.ones(rows)
    values = _finite_array(weights, "weights")
    if values.shape != (rows,):
        raise ValueError("weights must be a vector aligned with z")
    if np.any(values < 0):
        raise ValueError("weights must be nonnegative")
    if not np.any(values > 0):
        raise ValueError("weights must have a positive value")
    return values


def _positions(mask: NDArray[np.bool_]) -> IndexArray:
    """The positions at which ``mask`` holds, read-only, in bytes of their own."""
    found = np.flatnonzero(mask).tobytes()
    positions: IndexArray = np.frombuffer(found, dtype=np.intp)
    return positions


# --------------------------------------------------------------------- the formulas


def _negative(matrix: FloatArray) -> FloatArray:
    """``-matrix``, read-only: ``-C`` or ``-H``, where ``C`` may be indefinite."""
    return _immutable(-matrix)


def _weighted_moment(
    design: FloatArray,
    weights: FloatArray,
    residual: FloatArray,
    *,
    compensated: bool = False,
) -> FloatArray:
    """``S = X'(a r)``; the weight multiplies ``r`` before projection."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weighted = weights * residual
        if compensated:
            value = _signed_moment(design, weighted)
        else:
            value = design.T @ weighted
    return _immutable(_finite_result(value, "moment"))


@cache
def _native_product_limbs() -> Callable[[FloatArray, FloatArray], NDArray[np.int64]] | None:
    """Use the compiled projection when the optional extension provides it."""
    try:
        from powermean._native.iols._kernel_cpp import _signed_product_limbs
    except ImportError:
        return None
    return _signed_product_limbs


def _signed_moment(design: FloatArray, weighted: FloatArray) -> FloatArray:
    """Round each accurately summed score once on the Newton and check paths."""
    product_limbs = _native_product_limbs()
    if (product_limbs is not None and len(weighted) <= 1 << 31
            and design.flags.c_contiguous and design.flags.aligned
            and weighted.flags.c_contiguous and weighted.flags.aligned):
        try:
            columns = product_limbs(design, weighted)
        except ValueError as error:
            raise FloatingPointError(str(error)) from error
        return np.array([
            _round_score(sum(int(limbs[i]) << (32*int(i)) for i in np.flatnonzero(limbs)), 1074)
            for limbs in columns
        ])
    return np.array([_sum_products(column * weighted) for column in design.T])


def _sum_products(products: FloatArray) -> float:
    """Sum the column's rounded products exactly, reusing its buffer as scratch."""
    # frexp writes x = f * 2**e, with 53 bits in f and e >= -1073. Split
    # f into signed integer digits of 26 and 27 bits. Within a block every
    # partial bin sum fits in 53 bits even with all signs equal. Across
    # exponents and blocks Python integers preserve cancellation and range.
    block_rows = 1 << 20
    total = 0
    for start in range(0, len(products), block_rows):
        part = products[start : start + block_rows]
        exponent = np.empty(part.size, dtype=np.intp)
        np.frexp(part, out=(part, exponent))
        if not np.isfinite(part).all():
            raise FloatingPointError("moment has a nonfinite row product")
        exponent += 1073
        part *= 2.0**26
        head = np.trunc(part)
        part -= head
        part *= 2.0**27
        high = np.bincount(exponent, weights=head)
        low = np.bincount(exponent, weights=part)
        for i in np.flatnonzero((high != 0) | (low != 0)):
            digit = (int(high[i]) << 27) + int(low[i])
            total += digit << int(i)
    return _round_score(total, 1073 + 53)


def _round_score(total: int, denominator_shift: int) -> float:
    try:
        return total / (1 << denominator_shift)
    except OverflowError as error:
        raise FloatingPointError("moment is not representable in float64") from error


def _weighted_product(
    design: FloatArray, weights: FloatArray, row_weight: FloatArray, name: str
) -> FloatArray:
    """``X' (X * (a v)[:, None])``, as S6 forms a Jacobian: ``C`` or ``H``."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        value: FloatArray = design.T @ (design * (weights * row_weight)[:, None])
    return _immutable(_finite_result(value, name))


def _weighted_contributions(
    design: FloatArray, weights: FloatArray, residual: FloatArray
) -> FloatArray:
    """The rows ``a_i r_i x_i'``: ``X * (a r)[:, None]``, where S6 forms ``X * r``."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        value: FloatArray = design * (weights * residual)[:, None]
    return _immutable(_finite_result(value, "contribution matrix"))


def _weighted_criterion(weights: FloatArray, terms: FloatArray) -> float:
    """``L = sum_i a_i l_i``, the criterion of file 01, Section 5.1, with weights."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = float(np.sum(weights * terms))
    if not math.isfinite(total):
        raise FloatingPointError("criterion is not representable in float64")
    return total


# ---------------------------------------------------------------------- the records


@dataclass(frozen=True, eq=False)
class SamplingUnits:
    """The sampling units of the joint system without effects: its active rows.

    ``DESIGN.md``, Section 5.3.  ``identifiers`` are the positions among the input rows
    of the rows of positive weight, in increasing order: the ``i``-th contribution, and
    the ``i``-th entry of every row array of an evaluation, belong to the input row
    ``identifiers[i]``.  ``inactive`` are the positions of the rows of zero weight,
    which enter no arithmetic; ``nobs`` counts every input row.  Read-only arrays.  The
    alignment of one system, not the sample accounting of the interface (task M0.20).
    """

    identifiers: IndexArray
    inactive: IndexArray
    nobs: int


@dataclass(frozen=True, eq=False)
class JointEvaluation:
    """One evaluation of the joint system: rows, weights, sums and contributions.

    Row arrays are on the active rows, in the order of ``units.identifiers``, under the
    names of S6 ``ScoreEvaluation``: ``log_mean`` (``q``), ``residual`` (``r``),
    ``curvature`` (``c``) and ``expected_curvature`` (``w``), unweighted, beside the
    raw ``weights``.  ``moment``, ``bread`` and ``information`` are ``S``, ``C`` and
    ``H``; ``jacobian`` is ``-C`` and ``expected_jacobian`` is ``-H``.  No criterion
    (:meth:`JointSystem.criterion`).  Read-only arrays.
    """

    gamma: FloatArray
    log_mean: FloatArray
    residual: FloatArray
    curvature: FloatArray
    expected_curvature: FloatArray
    weights: FloatArray
    moment: FloatArray
    bread: FloatArray
    information: FloatArray
    contributions: FloatArray
    units: SamplingUnits

    @property
    def jacobian(self) -> FloatArray:
        """``-C``, the literal Jacobian ``dS/dgamma'`` of the moment."""
        return _negative(self.bread)

    @property
    def expected_jacobian(self) -> FloatArray:
        """``-H``, the expected Jacobian of the moment."""
        return _negative(self.information)


@dataclass(frozen=True, eq=False)
class JointReplay:
    """One fresh original score; form same-point inference products on demand.

    Only owned, read-only rows enter this internal route. Its scalar replay
    neither factors nor requires the range of an unrequested bread.
    """

    gamma: FloatArray
    log_mean: FloatArray
    residual: FloatArray
    curvature: FloatArray
    expected_curvature: FloatArray
    weights: FloatArray
    units: SamplingUnits
    design: FloatArray = field(repr=False)
    compensated: bool

    @cached_property
    def moment(self) -> FloatArray:
        """The sum moment, using the signed exterior accumulation where applicable."""
        return _weighted_moment(self.design, self.weights, self.residual, compensated=self.compensated)

    def averaged_score(self, *, represented: bool) -> FloatArray:
        """The native average, with the operations of the provider that solved it."""
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            total = np.sum(self.weights)
            if represented:
                # The compensated original-row Newton chart sums before scaling.
                value = self.moment / total
            else:
                # LinearModelLoss weights and normalizes each row before X'.
                value = self.design.T @ ((self.weights * self.residual) / total)
        return _finite_result(value, "averaged original score")


    @cached_property
    def bread(self) -> FloatArray:
        """The observed sum-moment bread."""
        return _weighted_product(self.design, self.weights, self.curvature, "observed bread")

    @cached_property
    def information(self) -> FloatArray:
        """The expected sum-moment information."""
        return _weighted_product(self.design, self.weights, self.expected_curvature, "expected information")

    @cached_property
    def contributions(self) -> FloatArray:
        """The original row contributions in the solver's coordinates."""
        return _weighted_contributions(self.design, self.weights, self.residual)

    @property
    def jacobian(self) -> FloatArray:
        """The signed observed moment derivative."""
        return _negative(self.bread)

    @property
    def expected_jacobian(self) -> FloatArray:
        """The signed expected moment derivative."""
        return _negative(self.information)


@runtime_checkable
class EstimatingSystem(Protocol):
    """An estimating system on dense arrays without effects (``DESIGN.md``, 5.3).

    ``dimension`` and ``units``; ``evaluate`` returns the moment, its observed and
    expected Jacobians and the unit contributions, and ``criterion`` the criterion
    alone, whose gradient is minus the moment.  Separate calls: a line search needs the
    criterion only, and the derivatives do not need it.
    """

    @property
    def dimension(self) -> int:
        """The number of coefficients."""
        ...

    @property
    def units(self) -> SamplingUnits:
        """The sampling units, to which the contributions are aligned."""
        ...

    def evaluate(self, theta: ArrayLike, /) -> JointEvaluation:
        """Moment, Jacobians and contributions at ``theta``, without the criterion."""
        ...

    def criterion(self, theta: ArrayLike, /) -> float:
        """The criterion at ``theta``, alone."""
        ...


# ----------------------------------------------------------------------- the system


@dataclass(frozen=True, eq=False, init=False)
class JointSystem:
    """The joint system without effects, on dense arrays (file 01, Section 5.1).

    Parameters
    ----------
    z : array
        Transformed outcome, nonnegative and finite, one value per row.
    design : array
        Dense design ``X``, finite, one row per value of ``z`` and at least one column.
        No column is removed for its rank.
    variance : PowerVariance or NB2Variance
        The working variance, of exact type, as :mod:`powermean.model.rows` requires.
    offset : float or array, optional
        Transformed offset ``o``: zero if omitted, the same value for every row if a
        scalar, else one value per row.
    weights : array, optional
        Fixed nonnegative observation weights ``a``, one per row and not all zero; one
        for every row if omitted.

    Notes
    -----
    The inputs are stored validated and resolved, as owned read-only arrays; the
    ``active_`` fields hold the rows of positive weight, on which every evaluation
    runs.  Invalid inputs raise ``ValueError``, another variance type ``TypeError``.
    """

    z: FloatArray = field(repr=False)
    design: FloatArray = field(repr=False)
    variance: PowerVariance | NB2Variance
    offset: FloatArray = field(repr=False)
    weights: FloatArray = field(repr=False)
    units: SamplingUnits = field(repr=False)
    active_z: FloatArray = field(repr=False)
    active_design: FloatArray = field(repr=False)
    active_offset: FloatArray = field(repr=False)
    active_weights: FloatArray = field(repr=False)
    active_exposure: FloatArray | None = field(repr=False)
    _at_point: tuple[FloatArray, RowEvaluation | str] | None = field(repr=False)
    component_score: float = field(repr=False)

    def __init__(
        self,
        z: ArrayLike,
        design: ArrayLike,
        *,
        variance: PowerVariance | NB2Variance,
        offset: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        exposure: ArrayLike | None = None,
    ) -> None:
        if type(variance) not in (PowerVariance, NB2Variance):
            raise TypeError("variance must be a supported built-in working variance")
        outcome, matrix = _outcome_and_design(z, design)
        values = _weights(weights, outcome.size)
        given = {
            "z": outcome,
            "design": matrix,
            "offset": _offset(offset, outcome.size),
            "weights": values,
        }
        active = values > 0
        raw_exposure = None
        if exposure is not None:
            raw = _finite_array(exposure, "exposure")
            if (
                not isinstance(variance, PowerVariance)
                or variance.tau != 1.0
                or raw.shape != outcome.shape
                or np.any(raw <= 0.0)
                or not np.array_equal(np.log(raw), given["offset"])
            ):
                raise ValueError("raw exposure must match the Poisson log offset")
            raw_exposure = _immutable(raw[active])
        object.__setattr__(self, "active_exposure", raw_exposure)
        for name, value in given.items():
            owned = _immutable(value)
            kept = owned if active.all() else _immutable(owned[active])
            object.__setattr__(self, name, owned)
            object.__setattr__(self, f"active_{name}", kept)
        units = SamplingUnits(_positions(active), _positions(~active), int(active.size))
        object.__setattr__(self, "variance", variance)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "_at_point", None)
        object.__setattr__(self, "component_score", 0.)

    def at_point(
        self, coefficients: FloatArray, rows: RowEvaluation | str, *, component_score: float = 0.,
    ) -> JointSystem:
        """Use the represented rows or their evaluation error at this point."""
        if not isinstance(rows, str) and rows.score.shape != self.active_z.shape:
            raise ValueError("point rows must match the active equation")
        point = copy(self)
        object.__setattr__(point, "_at_point", (_immutable(self._coefficients(coefficients)), rows))
        object.__setattr__(point, "component_score", component_score)
        return point

    def _point_rows(self, coefficients: FloatArray) -> RowEvaluation | None:
        if self._at_point is None:
            return None
        expected, rows = self._at_point
        if not np.array_equal(coefficients, expected):
            raise ValueError("coefficients must name the represented point")
        if isinstance(rows, str):
            raise FloatingPointError(rows)
        return rows

    @property
    def dimension(self) -> int:
        """The number of coefficients: the columns of the design."""
        return int(self.design.shape[1])

    def _coefficients(self, gamma: ArrayLike) -> FloatArray:
        """``gamma`` as a finite vector, one value per column (as S6)."""
        coefficients = _finite_array(gamma, "gamma")
        if coefficients.shape != (self.dimension,):
            raise ValueError("gamma must match the number of design columns")
        return coefficients

    def _index(self, coefficients: FloatArray) -> FloatArray:
        """``q = X gamma + o`` on the active rows, as S6 forms it."""
        rows = self._point_rows(coefficients)
        if rows is not None:
            return rows.log_mean
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            q: FloatArray = self.active_design @ coefficients + self.active_offset
        return _finite_result(q, "index")

    def _rows(self, coefficients: FloatArray) -> RowEvaluation:
        """The rows of :func:`powermean.model.rows.evaluate_rows` at the index."""
        rows = self._point_rows(coefficients)
        if rows is not None:
            return rows
        if self.active_exposure is not None:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                linear = self.active_design @ coefficients
                q = _finite_result(linear + self.active_offset, "index")
            return poisson_exposure_rows(self.active_z, q, linear, self.active_exposure)
        q = self._index(coefficients)
        return evaluate_rows(self.active_z, q, variance=self.variance)

    def log_mean(self, gamma: ArrayLike) -> FloatArray:
        """The index ``q = X gamma + o`` of the active rows (S6 ``log_mean``)."""
        return _immutable(self._index(self._coefficients(gamma)))

    def residual(self, gamma: ArrayLike) -> FloatArray:
        """The score residual ``r`` of the active rows, unweighted (S6 ``residual``)."""
        return self._rows(self._coefficients(gamma)).score

    def _moment(self, rows: RowEvaluation) -> FloatArray:
        """``S`` from the score residuals of the rows."""
        return _weighted_moment(
            self.active_design,
            self.active_weights,
            rows.score,
            compensated=outside_convex(self.variance),
        )

    def _bread(self, rows: RowEvaluation) -> FloatArray:
        """``C`` from the curvature weights of the rows."""
        curvature = rows.observed_curvature
        return _weighted_product(
            self.active_design, self.active_weights, curvature, "observed bread"
        )

    def _information(self, rows: RowEvaluation) -> FloatArray:
        """``H`` from the information weights of the rows."""
        weight = rows.fisher_curvature
        return _weighted_product(
            self.active_design, self.active_weights, weight, "expected information"
        )

    def _contributions(self, rows: RowEvaluation) -> FloatArray:
        """The contributions from the score residuals of the rows."""
        return _weighted_contributions(
            self.active_design, self.active_weights, rows.score
        )

    def contributions(self, gamma: ArrayLike) -> FloatArray:
        """The rows ``a_i r_i x_i'`` of the active rows (S6 ``contributions``)."""
        return self._contributions(self._rows(self._coefficients(gamma)))

    def moment(self, gamma: ArrayLike) -> FloatArray:
        """``S = X'(a r)``, a sum (S6 ``moment``, which divides by the rows)."""
        return self._moment(self._rows(self._coefficients(gamma)))

    def jacobian(self, gamma: ArrayLike) -> FloatArray:
        """``-C``, the literal Jacobian ``dS/dgamma'`` (S6 ``jacobian``, averaged)."""
        return _negative(self._bread(self._rows(self._coefficients(gamma))))

    def expected_jacobian(self, gamma: ArrayLike) -> FloatArray:
        """``-H``, the expected Jacobian (S6 ``expected_jacobian``, averaged)."""
        return _negative(self._information(self._rows(self._coefficients(gamma))))

    def replay(self, gamma: ArrayLike) -> JointReplay:
        """Independently reevaluate the native moment before requested inference."""
        coefficients = self._coefficients(gamma)
        rows = self._rows(coefficients)
        return JointReplay(
            _immutable(coefficients), rows.log_mean, rows.score, rows.observed_curvature,
            rows.fisher_curvature, self.active_weights, self.units, self.active_design,
            compensated=outside_convex(self.variance),
        )

    def evaluate(self, gamma: ArrayLike) -> JointEvaluation:
        """The rows, the moment, both Jacobians and the contributions at ``gamma``.

        One evaluation of the rows serves every aggregate; the criterion is not
        evaluated.  Raises ``FloatingPointError`` where the index, a row or an
        aggregate is not representable in float64.
        """
        coefficients = self._coefficients(gamma)
        rows = self._rows(coefficients)
        return JointEvaluation(
            gamma=_immutable(coefficients),
            log_mean=rows.log_mean,
            residual=rows.score,
            curvature=rows.observed_curvature,
            expected_curvature=rows.fisher_curvature,
            weights=self.active_weights,
            moment=self._moment(rows),
            bread=self._bread(rows),
            information=self._information(rows),
            contributions=self._contributions(rows),
            units=self.units,
        )

    def criterion(self, gamma: ArrayLike) -> float:
        """``L = sum_i a_i l_i`` at ``gamma``, from the criterion of the rows alone.

        No score, curvature or information weight is evaluated.  Raises
        ``FloatingPointError`` where the index, the criterion of a row or their
        weighted sum is not representable in float64.
        """
        q = self._index(self._coefficients(gamma))
        terms = evaluate_criterion(self.active_z, q, variance=self.variance)
        return _weighted_criterion(self.active_weights, terms)
