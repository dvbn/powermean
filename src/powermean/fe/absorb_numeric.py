"""Range-checked primitives of the weighted absorption: means, walks, lifts, products.

``design/02_computation.md``, Sections 5.2 and 8.1 (weighted alternating projections
on all columns at once, no dense indicator matrix); ``design/06_reuse_map.md``,
``fe/absorb`` (an adaptation of S1 ``fe_direct.within`` and S6 ``PreparedWithin``, not
a port); the adopted contract ``plan/evidence/M1.4_contract.txt``, Sections B and C;
decision D51.  Task M1.4.  Nothing here decides a budget, a stopping or a status: the
orchestration is :mod:`powermean.fe.absorb` and the accelerated recurrence
:mod:`powermean.fe.absorb_acceleration`.

Notation.  ``Y`` or ``z`` is an ``n``-by-``k`` matrix of values, ``w`` the row weights,
block ``b`` of the accepted grouping (:mod:`powermean.fe.groups`) has codes ``c_b``
and ``L_b`` levels, its level totals are ``d_b[g] = sum_{c_b(i) = g} w_i``, and a
block coefficient array ``a_b`` is ``L_b``-by-``k``.  The weighted mean of block ``b``
is ``M_b(z)[g, j] = sum_{c_b(i) = g} w_i z_ij / d_b[g]`` and its projection
``Q_b z = z - M_b(z)[c_b, :]``.  A walk applies ``Q`` along an order of blocks and
accumulates the subtracted means as block coefficients, whose lift
``lift(a) = sum_b a_b[c_b, :]`` is the subtracted component in real arithmetic.

Weights.  Nonnegative finite row weights with a finite strictly positive total at
every level of every block (:func:`prepare_weights`).  A row of zero weight is kept
in its position, enters every product as an exact zero and is never a divisor; no
weight is floored, clipped, normalized or dropped.  Positive totals make each block
projection well defined; they are not a certificate of full weighted rank or of
unique fitted values on zero-weight rows.

Range (contract Section C).  Every arithmetic operation of this module runs under
``numpy.errstate(all="raise")``: an invalid operation, an overflow, a division by
zero or an inexact underflow raises ``FloatingPointError`` and no later finite value
erases it.  IEEE binary64 and NumPy signal underflow only for a result that is tiny
AND inexact, so an exactly representable subnormal product or quotient passes and a
nonzero product rounded to zero refuses (the contract's witness ``w = 2^-1074``,
``z = 1/2``); exact zeros and exact cancellations pass.  Additions never produce an
inexact tiny result in binary64, so the checked scope of the reductions is overflow
and invalid, which the accepted reduction reports.  The primitives the checks rely
on (``multiply``, ``divide``, ``add``, ``subtract`` and ``add.at`` through
:func:`powermean.fe.reductions.group_sum`) are exercised for exactly this behavior
by ``tests/fe/test_absorb_numeric.py``, short and SIMD-length arrays alike.  No
floor, bound, rescaling or substitute tolerance exists here.

Order of operations, documented for the comparisons.  Means: the products ``w_i
z_ij``, then the sequential row-order sum of each level through ``group_sum`` (the
S6 ``np.add.at`` order), then the division by the total.  Walk: for each visited
block, the means of the current rows, the coefficients increased by them, the rows
decreased by their gathered means.  Lift: the gathered coefficients added in block
order.  Inner products: ``(a_ij b_ij) w_i`` summed in row order through the same
reduction.  These are the adapted mechanics, documented, not a claim of bitwise
parity with any source routine; ``tools/verify_ports_absorb.py`` compares the
components that share a domain with S1 and S6.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from powermean.data.sample_fe_source import _owns_initial_native_grouping
from powermean.fe import reductions as _reductions
from powermean.fe.groups import Block as _Block
from powermean.fe.groups import Grouping as _Grouping
from powermean.fe.reductions import (
    _codes,
    _integer,
    _values,
    group_sum,
    immutable_array,
)
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray

Block = _Block
Grouping = _Grouping
Coefficients = tuple[FloatArray, ...]
BoolArray = np.ndarray[tuple[int], np.dtype[np.bool_]]
type InputReductions = Callable[
    [FloatArray], Callable[[IndexArray, int, int], FloatArray] | None
]

WEIGHTS = "weights must be a real vector with one finite nonnegative value per row"
TOTALS = "every level of every block must have a finite positive total weight"
GROUPING = "grouping must be a Grouping record"


# ------------------------------------------------------------- checked arithmetic


def _checked(operation: Callable[[], FloatArray], what: str) -> FloatArray:
    """Run ``operation`` with every floating-point condition raised, named by ``what``.

    Invalid, overflow, division by zero and inexact underflow stop the evaluation
    with ``FloatingPointError``; the message names the operation and the condition.
    """
    with np.errstate(all="raise"):
        try:
            return operation()
        except FloatingPointError as error:
            raise FloatingPointError(f"{what}: {error}") from error


def checked_product(a: FloatArray, b: FloatArray, what: str = "product") -> FloatArray:
    """``a * b`` with NumPy broadcasting, every element range-checked."""
    return _checked(lambda: np.multiply(a, b), what)


def checked_sum(a: FloatArray, b: FloatArray, what: str = "sum") -> FloatArray:
    """``a + b`` with NumPy broadcasting, range-checked (overflow, invalid)."""
    return _checked(lambda: np.add(a, b), what)


def checked_difference(
    a: FloatArray, b: FloatArray, what: str = "difference"
) -> FloatArray:
    """``a - b`` with NumPy broadcasting, range-checked (overflow, invalid)."""
    return _checked(lambda: np.subtract(a, b), what)


def checked_quotient(
    a: FloatArray, b: FloatArray, what: str = "quotient"
) -> FloatArray:
    """``a / b`` with NumPy broadcasting, every element range-checked."""
    return _checked(lambda: np.divide(a, b), what)


def group_sums(values: FloatArray, codes: IndexArray, n_levels: int) -> FloatArray:
    """The sequential row-order sums of ``values`` by level, through ``group_sum``.

    The accepted reduction of :mod:`powermean.fe.reductions` raises on an overflow
    or an invalid sum; here it also runs with underflow raised, which an addition
    cannot signal, so that the reduction and the surrounding products share one
    error state.  ``values`` is a vector or a matrix with one row per code.

    Plain double one-column matrices use the checked row-order kernel on
    their owned column view. Generic inputs retain the original conversion
    and callback path, and vectors and wider matrices retain ``group_sum``.
    """
    if (
        type(values) is np.ndarray
        and values.dtype == np.float64
        and values.ndim == 2
        and values.shape[1] == 1
        and type(codes) is np.ndarray
        and codes.dtype.kind in "iu"
        and type(n_levels) is int
    ):
        return _checked(lambda: _column_sum(values, codes, n_levels), "group sum")
    return _checked(lambda: group_sum(values, codes, n_levels), "group sum")


def _column_sum(values: FloatArray, codes: IndexArray, count: int) -> FloatArray:
    """Keep D66's checks/copies, executing an owned single column as a vector."""
    a = _values(values)
    count = _integer(count, "count")
    c = _codes(codes, len(a), count)
    return _column_sum_rows(a, c, count)


def _column_sum_rows(a: FloatArray, c: IndexArray, count: int) -> FloatArray:
    """Sum one column in row order, replaying the original refusal path."""
    if (
        a.ndim == 2
        and a.shape[1] == 1
        and np.bincount is _reductions._BINCOUNT
        and c.dtype == np.intp
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            found = np.bincount(c, weights=a[:, 0], minlength=count)
        if np.isfinite(found).all():
            return immutable_array(found[:, None])
    out = np.zeros((count, *a.shape[1:]))
    with np.errstate(over="raise", invalid="raise"):
        if a.ndim == 2 and a.shape[1] == 1:
            try:
                np.add.at(out[:, 0], c, a[:, 0])
            except FloatingPointError as error:
                # Replay only a refusal on owned arrays to retain the installed
                # matrix diagnostic. Never return a successful replayed answer.
                out.fill(0.0)
                np.add.at(out, c, a)
                raise error
        else:
            np.add.at(out, c, a)
    if not np.isfinite(out).all():
        raise FloatingPointError("group sums are not representable")
    return immutable_array(out)


# -------------------------------------------------------------- prepared weights


def _zero_code_vector(n_rows: int) -> IndexArray:
    """An owned read-only vector of ``n_rows`` zero integer codes."""
    zeros: IndexArray = np.zeros(n_rows, dtype=np.intp)
    zeros.flags.writeable = False
    return zeros


@dataclass(frozen=True, eq=False)
class PreparedWeights:
    """The row weights and the level totals of every block of a grouping.

    Attributes
    ----------
    grouping : Grouping
        The accepted grouping whose blocks the totals follow; its arrays are owned
        and read-only already.
    weights : array of float
        One finite nonnegative weight per row, read-only and owned.
    totals : tuple of arrays of float
        ``d_b``, one finite strictly positive total per level of each block,
        read-only and owned.

    Notes
    -----
    Constructed by :func:`prepare_weights`, which checks one detached copy of the
    weights and sums it by level once.  A direct construction is checked the same
    way, and the totals it is given must equal those checked sums: they are compared,
    never trusted, and the record keeps its own.  Changed weights are a new record;
    nothing weight-dependent survives outside it.
    """

    grouping: Grouping
    weights: FloatArray
    totals: tuple[FloatArray, ...]

    def __post_init__(self) -> None:
        """Check the weights and the given totals; store owned read-only copies."""
        if not isinstance(self.grouping, Grouping):
            raise ValueError(GROUPING)
        weights, totals = _checked_weights(self.weights, self.grouping)
        given = tuple(self.totals)
        if len(given) != len(totals) or any(
            not np.array_equal(np.asarray(found), expected, equal_nan=False)
            for found, expected in zip(given, totals, strict=True)
        ):
            raise ValueError("totals must be the checked sums of the weights by level")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "totals", totals)
        object.__setattr__(self, "_zero_codes", _zero_code_vector(self.grouping.n_rows))

    @property
    def n_rows(self) -> int:
        """The number of rows."""
        return int(self.weights.size)

    @property
    def n_blocks(self) -> int:
        """The number of blocks."""
        return len(self.grouping.blocks)


def _weights(weights: ArrayLike, n_rows: int) -> FloatArray:
    """A finite nonnegative vector of ``n_rows`` doubles, or ``ValueError``."""
    if np.iscomplexobj(weights):
        raise ValueError(WEIGHTS)
    found: FloatArray = np.array(weights, dtype=np.float64, copy=True)
    if found.shape != (n_rows,) or not np.isfinite(found).all() or (found < 0).any():
        raise ValueError(WEIGHTS)
    return found


def _totals(weights: FloatArray, grouping: Grouping) -> tuple[FloatArray, ...]:
    """The checked level totals of every block, each finite and strictly positive."""
    totals = tuple(
        group_sums(weights, block.codes, block.n_levels) for block in grouping.blocks
    )
    if any(not np.isfinite(d).all() or (d <= 0).any() for d in totals):
        raise ValueError(TOTALS)
    return totals


def _checked_weights(
    weights: ArrayLike, grouping: Grouping
) -> tuple[FloatArray, tuple[FloatArray, ...]]:
    """One detached copy of the weights, checked, its totals, then a read-only copy.

    The weights are converted once, from the caller's object, into a copy of their
    own; the checks and the level sums read that copy, which is then kept read-only
    in bytes of its own.  Nothing the caller holds is read again.
    """
    found = _weights(weights, grouping.n_rows)
    totals = _totals(found, grouping)
    return immutable_array(found), totals


def _from_checked_weights(
    grouping: Grouping, owned: FloatArray, totals: tuple[FloatArray, ...]
) -> PreparedWeights:
    """Assemble ``PreparedWeights`` from already-validated owned weights and totals."""
    if not isinstance(grouping, Grouping):
        raise ValueError(GROUPING)
    prepared = object.__new__(PreparedWeights)
    object.__setattr__(prepared, "grouping", grouping)
    object.__setattr__(prepared, "weights", owned)
    object.__setattr__(prepared, "totals", totals)
    object.__setattr__(prepared, "_zero_codes", _zero_code_vector(grouping.n_rows))
    return prepared


def prepare_weights(grouping: Grouping, weights: ArrayLike) -> PreparedWeights:
    """The weights and the level totals of ``grouping``, checked and owned.

    The one checked construction of the record: the weights checked on a detached
    copy and summed by level once, each refusal raised where it was raised before
    (the type of the grouping is checked where the record is formed).  The record is
    assembled from these values rather than by a direct construction, which would
    check and sum the same copy again only to compare it with itself.

    Parameters
    ----------
    grouping : Grouping
        The accepted grouping of the blocks (:func:`powermean.fe.groups.encode_blocks`).
    weights : array_like
        One finite nonnegative weight per row; ``ValueError`` otherwise, or when a
        level of a block has no positive total weight (every row of zero weight).

    Raises
    ------
    FloatingPointError
        A total that is not representable.
    """
    owned, totals = _checked_weights(weights, grouping)
    return _from_checked_weights(grouping, owned, totals)


# ---------------------------------------------------------- means, walks, lifts


def group_means(
    z: FloatArray,
    block: int,
    prepared: PreparedWeights,
    *,
    _inputs: InputReductions | None = None,
) -> FloatArray:
    """``M_b(z)``: the weighted means of every column of ``z`` by level of block ``b``.

    The one range-checked mean path of the task: the weighted products, their
    sequential row-order sums by level and the division by the level totals, each
    refusing an invalid, overflowing or inexactly underflowing result.

    Parameters
    ----------
    z : array of float
        One row per observation, any number of columns.
    block : int
        The index of the block in the grouping.
    prepared : PreparedWeights
        The weights and totals.

    Returns
    -------
    array of float
        ``L_b`` rows, one column per column of ``z``.
    """
    encoded = prepared.grouping.blocks[block]
    products = checked_product(prepared.weights[:, None], z, "weighted product")
    try:
        consume = None if _inputs is None else _inputs(products)
    except MemoryError:
        consume = None  # Optional lowering only, before the required sum.
    sums = (
        group_sums(products, encoded.codes, encoded.n_levels)
        if consume is None
        else consume(encoded.codes, encoded.n_levels, block)
    )
    return checked_quotient(sums, prepared.totals[block][:, None], "weighted mean")


class Attempted:
    """A count of block operations begun: the attempted work of one walk or check.

    A block visit or a block-mean evaluation is attempted when its first operation
    begins, before that arithmetic can refuse, so an operation that refuses by range
    is counted.  The record is local to one operator application, sweep or fresh
    check and is never stored; the work record of the absorption reports its count
    beside the reserved budget units (contract C: exact visits and diagnostic passes).
    """

    __slots__ = ("count",)

    def __init__(self) -> None:
        """Start at zero."""
        self.count = 0

    def begin(self) -> None:
        """Count one block operation as attempted."""
        self.count += 1


def forward_order(n_blocks: int) -> tuple[int, ...]:
    """The forward sweep ``0, ..., G - 1``: every block once."""
    return tuple(range(n_blocks))


def symmetric_order(n_blocks: int) -> tuple[int, ...]:
    """The literal symmetric walk ``0, ..., G - 1, G - 2, ..., 0``: ``2G - 1`` visits.

    For one block it is the single visit ``(0,)``.
    """
    return (*range(n_blocks), *range(n_blocks - 2, -1, -1))


def zero_coefficients(grouping: Grouping, n_columns: int) -> Coefficients:
    """One ``L_b``-by-``k`` array of zeros per block: the cold coefficients."""
    return tuple(np.zeros((block.n_levels, n_columns)) for block in grouping.blocks)


def _all_positive_zeros(coefficients: Coefficients, grouping: Grouping) -> bool:
    """Whether ``coefficients`` is a plain tuple of positive-zero block matrices."""
    blocks = grouping.blocks
    if type(coefficients) is not tuple or len(coefficients) != len(blocks):
        return False
    columns = -1
    for block, a in zip(blocks, coefficients, strict=True):
        if (
            type(a) is not np.ndarray
            or a.dtype != np.float64
            or a.ndim != 2
            or a.shape[0] != block.n_levels
            or a.any()
            or np.signbit(a).any()
        ):
            return False
        if columns < 0:
            columns = a.shape[1]
        elif a.shape[1] != columns:
            return False
    return columns >= 0


def walk(
    z: FloatArray,
    prepared: PreparedWeights,
    order: Sequence[int],
    attempted: Attempted | None = None,
    *,
    _inputs: InputReductions | None = None,
) -> tuple[FloatArray, Coefficients, int]:
    """Apply ``Q_b`` along ``order``, accumulating the subtracted means by block.

    For each visited block: the means of the current rows, added to that block's
    coefficients; the rows decreased by their gathered means.  Returns the rows after
    the walk, the coefficients whose lift is the subtracted component in real
    arithmetic (the operator ``z - T z`` for the symmetric order), and the number of
    visits.  Every operation is range-checked; ``attempted``, when given, counts each
    visit as it begins, so that a refused visit is reported as attempted.
    """
    grouping = prepared.grouping
    if (
        type(_inputs) is _PresolveRows
        and _inputs.prepared is prepared
        and (attempted is None or type(attempted) is Attempted)
        and type(order) is tuple
        and all(type(i) is int for i in order)
        and _row_source()
    ):
        try:
            found = _inputs.walk(z, order)
        except MemoryError:
            found = None  # Its result and work are still private.
        if found is not None:
            rows, coefficients = found
            if attempted is not None:
                attempted.count += len(order)
            return rows, coefficients, len(order)
    rows = z
    delta = list(zero_coefficients(grouping, z.shape[1]))
    for block in order:
        if attempted is not None:
            attempted.begin()
        means = (
            group_means(rows, block, prepared, _inputs=_inputs)
            if _inputs is not None and group_means is _INPUT_CALLS[0]
            else group_means(rows, block, prepared)
        )
        delta[block] = checked_sum(delta[block], means, "accumulated means")
        gathered = means[grouping.blocks[block].codes]
        rows = checked_difference(rows, gathered, "projected rows")
    return rows, tuple(delta), len(order)


def lift(
    coefficients: Coefficients,
    grouping: Grouping,
    *,
    _inputs: InputReductions | None = None,
) -> FloatArray:
    """``sum_b a_b[c_b, :]`` by indexed gathers added in block order, range-checked."""
    if _all_positive_zeros(coefficients, grouping):
        return np.zeros((grouping.n_rows, coefficients[0].shape[1]), dtype=np.float64)
    if (
        type(_inputs) is _PresolveRows
        and _inputs.prepared.grouping is grouping
        and _row_source()
    ):
        try:
            native = _inputs.lift(coefficients)
        except MemoryError:
            native = None
        if native is not None:
            return native
    blocks = grouping.blocks
    found = coefficients[0][blocks[0].codes]
    checked_finite = False
    for block, a in zip(blocks[1:], coefficients[1:], strict=True):
        if (
            type(a) is np.ndarray
            and a.dtype == np.float64
            and a.shape == (block.n_levels, found.shape[1])
            and not a.any()
            and not np.signbit(a).any()
        ):
            if not checked_finite:
                if not np.isfinite(found).all():
                    raise FloatingPointError("lifted component is not representable")
                checked_finite = True
            zero_mask = found == 0.0
            if not zero_mask.any() or not np.signbit(found[zero_mask]).any():
                continue
        found = checked_sum(found, a[block.codes], "lifted component")
        checked_finite = True
    return found


def candidate(
    values: FloatArray,
    coefficients: Coefficients,
    grouping: Grouping,
    *,
    _inputs: InputReductions | None = None,
) -> FloatArray:
    """The authoritative residual ``Y - lift(a)``, range-checked."""
    if (
        type(values) is np.ndarray
        and values.dtype == np.float64
        and values.ndim == 2
        and values.shape[0] == grouping.n_rows
        and _all_positive_zeros(coefficients, grouping)
        and values.shape[1] == coefficients[0].shape[1]
        and np.isfinite(values).all()
    ):
        return values.copy()
    component = (
        lift(coefficients, grouping, _inputs=_inputs)
        if type(_inputs) is _PresolveRows and lift is _ROW_LIFT
        else lift(coefficients, grouping)
    )
    return checked_difference(values, component, "candidate")


def weighted_inner(
    prepared: PreparedWeights,
    a: FloatArray,
    b: FloatArray,
    *,
    _inputs: InputReductions | None = None,
) -> FloatArray:
    """``<a, b>_w`` per column: the row-order sum of ``(a_ij b_ij) w_i``, checked.

    Both products are range-checked; the sum runs through the same reduction as the
    means, every row in one level.
    """
    if (
        type(_inputs) is _PresolveRows
        and _inputs.prepared is prepared
        and _row_source()
    ):
        try:
            native = _inputs.inner(a, b)
        except MemoryError:
            native = None
        if native is not None:
            return native
    products = checked_product(a, b, "inner product term")
    weighted = checked_product(products, prepared.weights[:, None], "weighted term")
    codes: IndexArray | None = getattr(prepared, "_zero_codes", None)
    if codes is None:
        codes = _zero_code_vector(prepared.n_rows)
    sums = group_sums(weighted, codes, 1)
    found: FloatArray = sums[0]
    return found


# ------------------------------------------------------------ coefficient tuples


def select_columns(coefficients: Coefficients, columns: IndexArray) -> Coefficients:
    """The columns ``columns`` of every block array (an exact gather)."""
    return tuple(a[:, columns] for a in coefficients)


def replaced_columns(
    coefficients: Coefficients, columns: IndexArray, updated: Coefficients
) -> Coefficients:
    """Fresh block arrays with the columns ``columns`` replaced by ``updated``."""
    found: list[FloatArray] = []
    for full, part in zip(coefficients, updated, strict=True):
        copy: FloatArray = np.array(full, dtype=np.float64, copy=True)
        copy[:, columns] = part
        found.append(copy)
    return tuple(found)


def scaled(coefficients: Coefficients, scalars: FloatArray) -> Coefficients:
    """Each block array with every column multiplied by its scalar, checked."""
    return tuple(
        checked_product(a, scalars, "scaled coefficients") for a in coefficients
    )


def added(a: Coefficients, b: Coefficients) -> Coefficients:
    """Block by block ``a_b + b_b``, checked."""
    return tuple(
        checked_sum(x, y, "combined coefficients") for x, y in zip(a, b, strict=True)
    )


def subtracted(a: Coefficients, b: Coefficients) -> Coefficients:
    """Block by block ``a_b - b_b``, checked."""
    return tuple(
        checked_difference(x, y, "combined coefficients")
        for x, y in zip(a, b, strict=True)
    )


# ----------------------------------------------------------------- fresh check


@dataclass(frozen=True, eq=False)
class FreshCheck:
    """The weighted group means of one candidate over every block, level and column.

    Attributes
    ----------
    column_errors : array of float
        Per column, the maximum absolute weighted mean over every block and level,
        read-only and owned.
    maximum : float
        The maximum over the columns.
    """

    column_errors: FloatArray
    maximum: float

    def __post_init__(self) -> None:
        """Store the errors owned; the maximum must be theirs."""
        errors = immutable_array(self.column_errors)
        if errors.ndim != 1 or not errors.size or not np.isfinite(errors).all():
            raise ValueError("column errors must be a finite vector")
        if self.maximum != float(errors.max()):
            raise ValueError("maximum must be the largest column error")
        object.__setattr__(self, "column_errors", errors)

    def passing(self, tolerance: float) -> BoolArray:
        """Per column, whether the error is at most ``tolerance``; equality passes."""
        found: BoolArray = self.column_errors <= tolerance
        return found


def fresh_check(
    z: FloatArray,
    prepared: PreparedWeights,
    attempted: Attempted | None = None,
    *,
    _inputs: InputReductions | None = None,
) -> FreshCheck:
    """All ``M_b(z)`` from the same ``z``, current weights and totals (contract C).

    Every block is evaluated through :func:`group_means`; a range failure in any of
    them raises ``FloatingPointError`` and no check exists for that candidate.
    ``attempted``, when given, counts each block evaluation as it begins, so that the
    evaluation that refuses is reported as attempted and the blocks never reached are
    not.
    """
    errors = np.zeros(z.shape[1])
    try:
        if _inputs is not None and not (
            type(z) is np.ndarray
            and z.dtype == np.float64
            and (attempted is None or type(attempted) is _INPUT_CLASSES[3])
            and _input_original()
        ):
            _inputs = None
    except MemoryError:
        _inputs = None
    consume = None
    for block in range(prepared.n_blocks):
        if attempted is not None:
            attempted.begin()
        if _inputs is not None and (block == 0 or consume is not None):
            encoded = prepared.grouping.blocks[block]
            if block == 0:
                products = checked_product(
                    prepared.weights[:, None], z, "weighted product"
                )
                try:
                    consume = _inputs(products)
                except MemoryError:
                    consume = None  # Product already computed; never retry it.
            sums = (
                group_sums(products, encoded.codes, encoded.n_levels)
                if consume is None
                else consume(encoded.codes, encoded.n_levels, block)
            )
            means = checked_quotient(
                sums, prepared.totals[block][:, None], "weighted mean"
            )
            if consume is None:
                # Optional lowering declined/failed: the first original product
                # has served its mean. Do not keep it beside later generic rows.
                del products
        else:
            means = group_means(z, block, prepared)
        errors = np.maximum(errors, np.max(np.abs(means), axis=0))
    return FreshCheck(errors, float(errors.max()))


def _input_sum(a: FloatArray, codes: _reductions.IntArray, count: int) -> FloatArray:
    """Keep the existing one-column/replay or matrix kernel and checked context."""
    kernel = (
        _column_sum_rows if a.ndim == 2 and a.shape[1] == 1 else _reductions._sum_rows
    )
    return _checked(lambda: kernel(a, codes, count), "group sum")


_INPUT_CLASSES = PreparedWeights, Grouping, Block, Attempted
_INPUT_METHODS = tuple(
    (cls, name, vars(cls).get(name))
    for cls, names in (
        (
            PreparedWeights,
            (
                "__getattribute__",
                "__getattr__",
                "n_rows",
                "n_blocks",
                "grouping",
                "weights",
                "totals",
            ),
        ),
        (Grouping, ("__getattribute__", "__getattr__", "blocks")),
        (Block, ("__getattribute__", "__getattr__", "n_levels", "codes", "counts")),
        (Attempted, ("__getattribute__", "__getattr__", "begin")),
    )
    for name in names
)
_INPUT_CALLS = (
    group_means,
    group_sums,
    _column_sum,
    _column_sum_rows,
    _checked,
    checked_product,
    checked_quotient,
    _values,
    _integer,
    _codes,
    immutable_array,
    _input_sum,
    np.multiply,
    group_sum,
    _reductions._prepared_reductions,
)


def _input_original() -> bool:
    """Constant-size native producer check; no foreign class/getter is consulted."""
    try:
        if not (
            PreparedWeights is _INPUT_CLASSES[0]
            and Grouping is _INPUT_CLASSES[1]
            and Block is _INPUT_CLASSES[2]
            and Attempted is _INPUT_CLASSES[3]
        ):
            return False
        return all(
            vars(cls).get(name) is original for cls, name, original in _INPUT_METHODS
        ) and all(
            a is b
            for a, b in zip(
                (
                    group_means,
                    group_sums,
                    _column_sum,
                    _column_sum_rows,
                    _checked,
                    checked_product,
                    checked_quotient,
                    _values,
                    _integer,
                    _codes,
                    immutable_array,
                    _input_sum,
                    np.multiply,
                    group_sum,
                    _reductions._prepared_reductions,
                ),
                _INPUT_CALLS,
                strict=True,
            )
        )
    except MemoryError:
        return False


def _input_reductions(
    prepared: PreparedWeights, *, presolve_rows: bool = False,
) -> InputReductions | None:
    """One absorption's code-only reducer store, no values or numerical verdicts.

    Only immutable native weight/group records qualify. No requirement callback
    is present on this route. Later fresh buffers belong to their immediate
    original checked_product invocation, not to caller-supplied array flags.
    """
    try:
        if type(prepared) is not _INPUT_CLASSES[0] or not _input_original():
            return None
        grouping, weights = prepared.grouping, prepared.weights
        derived = type(grouping) is not Grouping
        if derived and not (
            presolve_rows
            and _owns_initial_native_grouping(grouping)
            and prepared.n_blocks == 3
        ):
            return None
        if (
            type(grouping.blocks) is not tuple
            or any(type(b) is not Block for b in grouping.blocks)
            or type(weights) is not np.ndarray
            or weights.dtype != np.float64
            or weights.dtype.metadata is not None
            or weights.ndim != 1
            or weights.flags.writeable
            or not weights.flags.c_contiguous
        ):
            return None

        def backed(a: object, dtype: type[np.float64] | type[np.int64]) -> bool:
            if (
                type(a) is not np.ndarray
                or a.dtype != dtype
                or a.dtype.metadata is not None
                or a.ndim != 1
                or a.flags.writeable
                or not a.flags.c_contiguous
            ):
                return False
            owner: object = a.base
            while type(owner) is np.ndarray:
                if (
                    owner.dtype != dtype
                    or owner.dtype.metadata is not None
                    or owner.flags.writeable
                    or not owner.flags.c_contiguous
                    or owner.nbytes != a.nbytes
                ):
                    return False
                owner = owner.base
            return type(owner) is bytes and len(owner) == a.nbytes

        if (
            not backed(weights, np.float64)
            or type(prepared.totals) is not tuple
            or len(prepared.totals) != len(grouping.blocks)
            or any(
                not backed(b.codes, np.int64)
                or not backed(b.counts, np.int64)
                or not backed(d, np.float64)
                for b, d in zip(grouping.blocks, prepared.totals, strict=True)
            )
        ):
            return None
        _, _, inputs = _reductions._prepared_reductions(
            sum_call=group_sums, sum_rows=_input_sum
        )

        def channel(
            values: FloatArray,
        ) -> Callable[[IndexArray, int, int], FloatArray] | None:
            try:
                return inputs(values) if _input_original() else None
            except MemoryError:
                return None

        if presolve_rows:
            lowered = _presolve_row_inputs(prepared, channel)
            # Without the row kernels a derived grouping keeps its original route.
            return None if derived and lowered is channel else lowered
        return channel
    except MemoryError:
        # Optional lifetime setup only. No weighted product or reduction ran.
        return None


# The compiled loops are local to the presolve absorption that owns the buffers.
# A declined operation goes through the complete original check from unchanged inputs.
_ROW_LIFT = lift
_ROW_CALLS = (
    checked_sum, checked_difference, np.add, np.subtract, np.divide,
    np.bincount, np.errstate, np.ascontiguousarray,
)


def _row_source() -> bool:
    return _input_original() and all(
        current is original
        for current, original in zip(
            (
                checked_sum, checked_difference, np.add, np.subtract, np.divide,
                np.bincount, np.errstate, np.ascontiguousarray,
            ),
            _ROW_CALLS,
            strict=True,
        )
    )


def _dense_operand(array: FloatArray) -> bool:
    return (
        type(array) is np.ndarray and array.dtype == np.float64
        and array.dtype.metadata is None and array.ndim == 2
    )


class _RowKernels(NamedTuple):
    walk: Callable[
        [
            FloatArray, FloatArray, tuple[IndexArray, ...],
            tuple[FloatArray, ...], tuple[int, ...],
        ],
        tuple[FloatArray, Coefficients] | None,
    ]
    lift: Callable[[Coefficients, tuple[IndexArray, ...], int, int], FloatArray | None]
    inner: Callable[[FloatArray, FloatArray, FloatArray], FloatArray | None]


@cache
def _native_rows() -> _RowKernels | None:
    try:
        from powermean._native.iols._kernel_cpp import (  # type: ignore[import-not-found]  # noqa: PLC0415
            _absorb_inner,
            _absorb_lift,
            _absorb_walk,
        )
    except ImportError:
        return None
    return _RowKernels(_absorb_walk, _absorb_lift, _absorb_inner)


class _PresolveRows:
    """The existing reducer and optional row operations for one presolve call."""

    def __init__(
        self,
        prepared: PreparedWeights,
        reductions: InputReductions,
        kernels: _RowKernels,
    ) -> None:
        self.prepared = prepared
        self.reductions = reductions
        self.kernels = kernels
        self.codes = tuple(block.codes for block in prepared.grouping.blocks)

    def __call__(
        self, values: FloatArray
    ) -> Callable[[IndexArray, int, int], FloatArray] | None:
        return self.reductions(values)

    def walk(
        self, z: FloatArray, order: tuple[int, ...]
    ) -> tuple[FloatArray, Coefficients] | None:
        if not _dense_operand(z):
            return None
        return self.kernels.walk(
            np.ascontiguousarray(z),
            self.prepared.weights,
            self.codes,
            self.prepared.totals,
            order,
        )

    def lift(self, coefficients: Coefficients) -> FloatArray | None:
        if type(coefficients) is not tuple or len(coefficients) != 3 or not all(
            _dense_operand(a) for a in coefficients
        ):
            return None
        return self.kernels.lift(
            tuple(np.ascontiguousarray(a) for a in coefficients),
            self.codes,
            self.prepared.n_rows,
            coefficients[0].shape[1],
        )

    def inner(self, a: FloatArray, b: FloatArray) -> FloatArray | None:
        if not (_dense_operand(a) and _dense_operand(b)):
            return None
        return self.kernels.inner(
            np.ascontiguousarray(a), np.ascontiguousarray(b), self.prepared.weights,
        )


def _presolve_row_inputs(
    prepared: PreparedWeights, inputs: InputReductions
) -> InputReductions:
    """Offer the implemented three-block kernel shape to presolve callers."""
    if prepared.n_blocks != 3:
        return inputs
    try:
        kernels = _native_rows()
        if kernels is not None:
            return _PresolveRows(prepared, inputs, kernels)
    except MemoryError:
        pass  # Optional setup before any numerical work.
    return inputs
