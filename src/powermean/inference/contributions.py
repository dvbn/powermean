"""The influence record of a candidate: its map, contributions, weights and count.

``design/04_inference_and_effects.md``, Sections 1, 2.2 and 3; decisions D41 and D51.
A candidate ``gamma_hat`` of a sum moment ``S(gamma) = sum_i s_i(gamma)`` has the
first-order representation

    gamma_hat - gamma_0 = A sum_i s_i + o(1),    A = C^-1,    C = -dS/dgamma'

where ``C`` is the observed bread of the equation actually solved, at the candidate:
never the expected information, nor the curvature of an artificial regression.
:class:`Influence` keeps what every covariance of the candidate needs, so that a
covariance can be formed again, with other cluster codes, without refitting: the
candidate, the literal Jacobian ``-C``, the map ``A``, which
:func:`powermean.inference.influence.moment_influence_map` forms from ``-C``, the
contributions ``s_i`` of the sampling units, their raw weights, the units themselves
(the positions of the rows among the input rows), the kind of the weights and the
statistical count ``N``.  ``A s_i`` sums to the first-order change of ``gamma``; the
normalization that the primitives of :mod:`powermean.inference.vcov` expect is formed
by :mod:`powermean.inference.convention`, not here.

Two sources.

- :func:`joint_influence` reads a :class:`~powermean.systems.joint.JointEvaluation`,
  the record that the certificate forms afresh at its candidate: ``-C`` is its
  ``jacobian`` (``C`` its ``bread``), and ``s_i = a_i r_i x_i`` its contributions, on
  its rows of positive weight.  It is the derivative of the sum, not of the average:
  ``-C``, not ``-C/n``.
- :func:`linear_influence` reads a :class:`~powermean.solve.linear.LinearCandidate` of
  the linear path, at full column rank, with the design ``X`` that its solve received
  (every input row, in their order), which the candidate does not hold.  The normal
  equations ``X'(a e) = 0`` give ``C = X' diag(a) X`` and ``s_i = a_i e_i x_i``, from
  the candidate's coefficients and residuals, formed by the products of the joint
  system with a unit curvature.  It is not a ``JointEvaluation``, and it is no fresh
  reassessment of the candidate, which would also need the original response and
  offset: a covariance is never a certificate.

Counts.  ``N`` is the number of observations of the ``"stata"`` factors (file 04,
Section 3): for frequency weights the total of the counts of the rows of positive
weight, summed in integer arithmetic; otherwise the number of those rows.  It is never
``units.nobs``, which counts rows of zero weight, and for frequency weights never the
number of stored rows.  Frequency weights are exact counts, as the frequency weights
of the dense reference of task M0.6 (``powermean.testing.reference``, after the expreg
weights) and the integer frequency weights of Stata: each must be an integer-valued
double of at most ``2^53``, and so must their total; a fractional or larger value
raises ``ValueError``, and nothing is rounded.  The caller states the kind of the
weights, which is never inferred from their values.

Rows of zero weight enter no arithmetic, alignment or count: the evaluation and the
candidate hold only the rows of positive weight, and the design is read on those rows
alone, after a check of every row as the solve checked them.  The arrays of a record
are owned and read-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from powermean.inference.dense_action import needs_orthogonal_action, orthogonal_rows
from powermean.inference.influence import influence_values, moment_influence_map
from powermean.inference.numeric import finite_array
from powermean.model.rows import _immutable
from powermean.model.variance import FloatArray, _finite_result
from powermean.solve.linear import LinearCandidate
from powermean.systems.joint import (
    JointEvaluation,
    JointReplay,
    JointSystem,
    SamplingUnits,
    _weighted_contributions,
    _weighted_product,
)

# The largest count below which every integer is a double: a larger count may be the
# rounding of another, so it is refused, as the dense reference refuses it.
MAXIMUM_COUNT = 2**53


@dataclass(frozen=True, eq=False)
class Influence:
    """What every covariance of one candidate needs, without refitting.

    Attributes
    ----------
    gamma : array
        The candidate, one value per coefficient.
    jacobian : array
        ``-C``, the literal Jacobian of the sum moment at the candidate, observed.
    influence_map : array
        ``A = C^-1``, :func:`~powermean.inference.influence.moment_influence_map` of
        ``-C``.
    contributions : array
        The rows ``s_i``, one per row of positive weight, in the order of
        ``units.identifiers``.
    weights : array
        The raw weights of those rows.
    units : SamplingUnits
        The positions of those rows among the input rows, of the rows of zero weight,
        and the number of input rows.
    frequency : bool
        Whether the weights are frequency weights, as the caller stated.
    count : int
        ``N``: the total of the frequency counts, else the number of rows of positive
        weight.

    Notes
    -----
    The arrays must be aligned with the coefficients and the units; otherwise
    ``ValueError``.  They are stored as given, owned and read-only by their builders.
    """

    gamma: FloatArray
    jacobian: FloatArray
    influence_map: FloatArray
    contributions: FloatArray
    weights: FloatArray
    units: SamplingUnits
    frequency: bool
    count: int
    _direct_rows: FloatArray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Check that the arrays are aligned with the coefficients and the units."""
        size, rows = self.gamma.size, self.units.identifiers.size
        aligned = (
            self.gamma.shape == (size,)
            and self.jacobian.shape == (size, size)
            and self.influence_map.shape == (size, size)
            and self.contributions.shape == (rows, size)
            and self.weights.shape == (rows,)
            and (self._direct_rows is None or self._direct_rows.shape == (rows, size))
        )
        if not aligned:
            raise ValueError("the arrays of an influence record are not aligned")

    def row_values(self, *, scale_replicas: bool = False) -> FloatArray:
        """Coefficient influences, with one square-root count for a robust meat."""
        direct = self._direct_rows
        rows = self.contributions if direct is None else direct
        if scale_replicas:
            rows = _replicated_rows(rows, self.weights)
        return influence_values(rows, self.influence_map) if direct is None else rows

    def covariance_rows(self) -> FloatArray:
        """The influence rows for an ordinary covariance with its score map.

        As :meth:`row_values` where the rows are representable.  A mapped row
        beyond the doubles in working units is passed on as non-finite, never
        rounded: the ordinary estimators then contract the original scores and
        map exactly (``score_map``), whose reported covariance may be finite.
        """
        if self._direct_rows is not None:
            return self._direct_rows
        return mapped_rows(self.contributions, self.influence_map)


def mapped_rows(contributions: FloatArray, influence_map: FloatArray) -> FloatArray:
    """``s_i A'`` without the finiteness check of ``influence_values``.

    The same product, bit for bit, where it is representable; an overflow is
    kept as a non-finite entry for an exact replay from ``(s, A)``.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rows: FloatArray = contributions @ influence_map.T
    return _immutable(rows)


def _replicated_rows(contributions: FloatArray, weights: FloatArray) -> FloatArray:
    """``s_i / sqrt(f_i)`` for the meat of replicated observations."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rows: FloatArray = contributions / np.sqrt(weights)[:, None]
    return _finite_result(rows, "contribution matrix")


def statistical_count(weights: FloatArray, *, frequency: bool) -> int:
    """``N``: the exact total of frequency counts, else the number of rows.

    Parameters
    ----------
    weights : array
        The raw weights of the rows of positive weight.
    frequency : bool
        Whether they are frequency weights.

    Returns
    -------
    int
        The total of the counts, summed as integers, or the number of rows.

    Raises
    ------
    ValueError
        A frequency weight that is not a positive integer of at most ``2^53``, or a
        total above ``2^53``.
    """
    if not frequency:
        return int(weights.size)
    total = 0
    for value in weights.tolist():
        if not (value.is_integer() and 0 < value <= MAXIMUM_COUNT):
            raise ValueError(
                "frequency weights must be integer counts of at most 2**53"
            )
        total += int(value)
    if total > MAXIMUM_COUNT:
        raise ValueError("the total frequency count must not exceed 2**53")
    return total


def _check_frequency(frequency: object) -> None:
    """``frequency`` is a ``bool``; the kind of the weights is never inferred."""
    if not isinstance(frequency, bool):
        raise TypeError("frequency must be a bool")


def _verify_system_rows(
    evaluation: JointEvaluation | JointReplay, system: JointSystem, *, expected: bool
) -> None:
    """Bind ``evaluation`` to ``system``'s active rows and requested bread."""
    target = evaluation.information if expected else evaluation.bread
    curvature = evaluation.expected_curvature if expected else evaluation.curvature
    label = "expected information" if expected else "observed bread"
    if (
        not np.array_equal(system.active_weights, evaluation.weights)
        or system.units.nobs != evaluation.units.nobs
        or not np.array_equal(system.units.identifiers, evaluation.units.identifiers)
        or not np.array_equal(
            evaluation.contributions,
            _weighted_contributions(
                system.active_design, evaluation.weights, evaluation.residual
            ),
        )
        or not np.array_equal(
            target,
            _weighted_product(
                system.active_design, evaluation.weights, curvature, label
            ),
        )
    ):
        raise ValueError("the influence evaluation is not on the system's rows")


def _joint_influence_record(
    evaluation: JointEvaluation | JointReplay,
    *,
    frequency: bool,
    expected: bool,
    system: JointSystem | None = None,
) -> Influence:
    """Build an ``Influence`` record under observed or expected bread."""
    if type(evaluation) not in (JointEvaluation, JointReplay):
        raise TypeError("evaluation must be a JointEvaluation")
    _check_frequency(frequency)
    count = statistical_count(evaluation.weights, frequency=frequency)
    jacobian = evaluation.expected_jacobian if expected else evaluation.jacobian
    mapping = moment_influence_map(jacobian)
    direct = None
    if system is not None and needs_orthogonal_action(jacobian, mapping):
        _verify_system_rows(evaluation, system, expected=expected)
        direct = orthogonal_rows(system.active_design, evaluation, expected=expected)
    return Influence(
        gamma=evaluation.gamma,
        jacobian=jacobian,
        influence_map=mapping,
        contributions=evaluation.contributions,
        weights=evaluation.weights,
        units=evaluation.units,
        frequency=frequency,
        count=count,
        _direct_rows=None if direct is None else _immutable(direct),
    )


def joint_influence(
    evaluation: JointEvaluation | JointReplay, *, frequency: bool, system: JointSystem | None = None
) -> Influence:
    """The influence record of an evaluation of the joint system without effects.

    Parameters
    ----------
    evaluation : JointEvaluation
        The evaluation at the candidate, as the certificate formed it afresh.
    frequency : bool
        Whether the weights of the system are frequency weights.
    system : JointSystem, optional
        The fit's owner of the active design and weights. A continuation
        evaluation uses the same rows with its own working curvature.

    Returns
    -------
    Influence
        ``-C`` from the observed bread, its map, the contributions ``a_i r_i x_i``,
        the raw weights, the units and ``N``.

    Raises
    ------
    TypeError
        ``evaluation`` is not a ``JointEvaluation`` or ``frequency`` not a ``bool``.
    ValueError
        Invalid frequency counts, or a map that cannot be formed or represented.
    numpy.linalg.LinAlgError
        ``C`` is not of full rank.
    """
    return _joint_influence_record(
        evaluation, frequency=frequency, expected=False, system=system
    )


def expected_joint_influence(
    evaluation: JointEvaluation | JointReplay, *, frequency: bool, system: JointSystem | None = None
) -> Influence:
    """The expected-bread influence record of an evaluation of the joint system.

    Parameters
    ----------
    evaluation : JointEvaluation
        The evaluation at the candidate, as the certificate formed it afresh.
    frequency : bool
        Whether the weights of the system are frequency weights.
    system : JointSystem, optional
        The fit's owner of the active design and weights, used when an
        ill-conditioned weighted design requires orthogonal QR action.

    Returns
    -------
    Influence
        ``-H`` from the expected information ``X' diag(a w) X``, its inverse map,
        the contributions ``a_i r_i x_i``, the raw weights, the units and ``N``.
    """
    return _joint_influence_record(
        evaluation, frequency=frequency, expected=True, system=system
    )


def _active_design(design: ArrayLike, candidate: LinearCandidate) -> FloatArray:
    """The rows of positive weight of the design of the solve, checked whole first."""
    matrix = finite_array(design, "design")
    if matrix.shape != (candidate.units.nobs, candidate.dimension):
        raise ValueError(
            "design must have one row per input row of the solve "
            "and one column per coefficient"
        )
    active: FloatArray = matrix[candidate.units.identifiers]
    return active


def linear_influence(
    candidate: LinearCandidate, design: ArrayLike, *, frequency: bool
) -> Influence:
    """The influence record of a candidate of the linear path, with its design.

    Parameters
    ----------
    candidate : LinearCandidate
        The candidate of :func:`powermean.solve.linear.solve`, at full column rank.
    design : array_like
        The design ``X`` of that solve: one finite real row per input row, in their
        order, and one column per coefficient.
    frequency : bool
        Whether the weights of the solve are frequency weights.

    Returns
    -------
    Influence
        ``-C`` with ``C = X' diag(a) X``, its map, the contributions ``a_i e_i x_i``
        from the candidate's residuals, the raw weights, the units and ``N``.

    Raises
    ------
    TypeError
        ``candidate`` is not a ``LinearCandidate`` or ``frequency`` not a ``bool``.
    ValueError
        A candidate without coefficients, a design of another shape or that is not
        finite and real, invalid frequency counts, or a map that cannot be formed.
    FloatingPointError
        ``C`` or a contribution is not representable in float64.
    """
    if type(candidate) is not LinearCandidate:
        raise TypeError("candidate must be a LinearCandidate")
    _check_frequency(frequency)
    coefficients, residuals = candidate.coefficients, candidate.residuals
    if coefficients is None or residuals is None:
        raise ValueError(
            f"a candidate that ended with {candidate.reason!r} has no covariance"
        )
    count = statistical_count(candidate.weights, frequency=frequency)
    active = _active_design(design, candidate)
    weights = candidate.weights
    # The least-squares curvature of every row is one: the products of the joint
    # system with the row weight one give C = X' diag(a) X.
    bread = _weighted_product(active, weights, np.ones(weights.shape), "observed bread")
    jacobian = _immutable(-bread)
    return Influence(
        gamma=coefficients,
        jacobian=jacobian,
        influence_map=moment_influence_map(jacobian),
        contributions=_weighted_contributions(active, weights, residuals),
        weights=weights,
        units=candidate.units,
        frequency=frequency,
        count=count,
    )
