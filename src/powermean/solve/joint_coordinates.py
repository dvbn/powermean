"""Fit-owned coordinate actions for the joint solver's effect coefficients."""

from __future__ import annotations

from fractions import Fraction
from types import FunctionType
from typing import NamedTuple, cast

import numpy as np

from powermean.fe import absorb_numeric as _numeric
from powermean.fe import cancelled_joint_basis as _cancelled
from powermean.fe import certificate_basis as _basis
from powermean.fe import certificate_coordinates as _coordinates
from powermean.fe.certificate_basis import CertificateBasis, _RetainedHeaders
from powermean.fe.certificate_witness import (
    FactoredRows,
    HeadRecipe,
    HeadRows,
    OperationalBasis,
    PackedHeads,
    SparseValues,
    Witness,
    WitnessBlock,
    WitnessContext,
    WitnessProof,
)
from powermean.fe.groups import Grouping
from powermean.fe.reductions import immutable_array
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve import absorbed_direction as _direction

_ORIGINAL_COORDINATES = _coordinates.coordinates
_COORDINATE_CODE = _ORIGINAL_COORDINATES.__code__
_OPENING_GUARD = _coordinates._opening_original
_OPENING_CONTEXT = _coordinates._opening_context
_OPENING_GUARD_CODE = _OPENING_GUARD.__code__
_OPENING_CONTEXT_CODE = _OPENING_CONTEXT.__code__
_WITNESS_PROOF = _basis._witness_proof
_WITNESS_PROOF_CODE = _WITNESS_PROOF.__code__
_QUOTIENT_ACTION = _cancelled._coordinate_action
_QUOTIENT_ACTION_CODE = _QUOTIENT_ACTION.__code__
_FIT_CONSTRUCTION = _basis._construction_code(_basis._FIT_PREPARED_ISSUER)
_OPERATIONAL_CONSTRUCTION = _basis._construction_code(
    _basis._OPERATIONAL_PREPARED_ISSUER
)
_REFERENCES = WitnessContext.references
_REFERENCE_ADD = WitnessContext._add
_METHODS = tuple(
    (cls, name, method, method.__code__)
    for cls, name in (
        (WitnessContext, "references"),
        (WitnessContext, "_add"),
        (WitnessContext, "dependent"),
        (WitnessBlock, "witness"),
        (WitnessBlock, "iter_selected"),
        (WitnessProof, "witness"),
        (OperationalBasis, "references"),
        (OperationalBasis, "_add"),
        (OperationalBasis, "dependent"),
        (FactoredRows, "dependent"),
        (PackedHeads, "head"),
        (HeadRecipe, "at"),
        (HeadRows, "anchor"),
        (SparseValues, "at"),
    )
    for method in (cast(FunctionType, vars(cls)[name]),)
)


def _original() -> bool:
    """Check live producer bindings before consuming a previously built witness."""
    return (
        _coordinates.coordinates is _ORIGINAL_COORDINATES
        and _ORIGINAL_COORDINATES.__code__ is _COORDINATE_CODE
        and _coordinates._operational_context is _coordinates._OPERATIONAL_CONTEXT
        and _basis._packed_original is _basis._PACKED_GUARD
        and _basis._packed_original()
        and all(
            vars(cls).get(name) is method and method.__code__ is code
            for cls, name, method, code in _METHODS
        )
    )


def _issued_proof(
    basis: CertificateBasis,
) -> tuple[WitnessProof, _RetainedHeaders] | None:
    """Read the current exact proof through the existing fit's weak issuer."""
    if (
        _coordinates._opening_original is not _OPENING_GUARD
        or _coordinates._opening_context is not _OPENING_CONTEXT
        or _OPENING_GUARD.__code__ is not _OPENING_GUARD_CODE
        or _OPENING_CONTEXT.__code__ is not _OPENING_CONTEXT_CODE
        or _basis._witness_proof is not _WITNESS_PROOF
        or _WITNESS_PROOF.__code__ is not _WITNESS_PROOF_CODE
        or not _OPENING_GUARD()
    ):
        return None
    proof = _WITNESS_PROOF(basis)
    if proof is None:
        return None
    reader = vars(basis).get(_basis._GENERATED_RETAINED)
    if type(reader) is not FunctionType or reader.__code__ is not _FIT_CONSTRUCTION:
        return None
    scope, _, _ = reader()
    carried = _basis._produced_retained_action(basis, scope[2](), basis_only=True)
    if carried is None or carried[0] is not proof:
        return None
    return proof, carried[1]


def _proof_context(
    basis: CertificateBasis, proof: WitnessProof
) -> WitnessContext | None:
    """Admit the producer's exact context before the first full action."""
    context = proof.blocks[0].context
    if type(context) is WitnessContext:
        if basis.route != "connectivity":
            return context if _OPENING_CONTEXT(basis) is context else None
        if (
            context.factors is None
            and not context.dependent_columns
            and not context.dependent_values
        ):
            return context
    return None


class _WitnessMemo:
    """Demand exact witnesses from an authenticated fit-owned proof."""

    def __init__(
        self,
        context: OperationalBasis | WitnessContext,
        grouping: Grouping,
        headers: _RetainedHeaders,
        *,
        proof: WitnessProof | None = None,
    ) -> None:
        self.proof = context if proof is None else proof
        self.context = context
        self.grouping = grouping
        self.headers = headers
        self.columns = context.columns
        self.positions = context.positions
        self.components = context.components
        self._dependents: dict[int, Witness] = {}
        self._references: dict[tuple[int, int], Witness] = {}

    def dependent(self, column: int, minimum: int = 0) -> Witness:
        """Read a full witness once, in its original canonical order."""
        assert minimum == 0
        witness = self._dependents.get(column)
        if witness is None:
            witness = self.context.dependent(column)
            self._dependents[column] = witness
        return witness

    def _add(
        self,
        total: dict[int, int | Fraction],
        position: int,
        column: int,
        multiple: int,
        minimum: int = 0,
    ) -> None:
        """The original reference addition reads dependents from this memo."""
        _REFERENCE_ADD(self, total, position, column, multiple, minimum)

    def references(self, block: int, levels: list[int]) -> dict[int, Witness]:
        """Compose new references with the original exact batch producer."""
        missing = [level for level in levels if (block, level) not in self._references]
        if missing:
            for level, witness in _REFERENCES(self, block, missing).items():
                self._references[block, level] = witness
        return {level: self._references[block, level] for level in levels}


def _ordered_coordinates(
    basis: CertificateBasis, effects: tuple[FloatArray, ...], memo: _WitnessMemo
) -> FloatArray:
    """Apply full witnesses in the same floating-point order as coordinates."""
    positions = basis.positions
    if len(effects) != len(positions):
        raise ValueError("the effects belong to another grouping")
    alpha = np.zeros(basis.n_kept)
    with np.errstate(over="raise", invalid="raise"):
        for block, (place, values) in enumerate(zip(positions, effects, strict=True)):
            found = np.asarray(values, dtype=np.float64)
            if found.shape != place.shape:
                raise ValueError("the effects belong to another grouping")
            kept = place >= 0
            alpha[place[kept]] += found[kept]
            levels = np.flatnonzero(~kept & (found != 0)).tolist()
            columns = basis.columns[block]
            references = memo.references(
                block, [level for level in levels if columns[level] < 0]
            )
            for level in levels:
                column = int(columns[level])
                witness = references[level] if column < 0 else memo.dependent(column)
                for position, numerator, denominator in witness:
                    try:
                        ratio = numerator / denominator
                    except OverflowError as error:
                        raise FloatingPointError(str(error)) from error
                    alpha[position] += found[level] * ratio
    if not np.isfinite(alpha).all():
        raise FloatingPointError("the start coordinates are not representable")
    return immutable_array(alpha)


_FACTORED_MEMBERS = tuple(
    (
        owner,
        name,
        original,
        original.__code__ if type(original) is FunctionType else None,
    )
    for owner, names in (
        (_basis, ("_produced_retained_action",)),
        (_coordinates, ("_apply_reporting_rows",)),
        (
            _direction,
            (
                "_normalize_with_plan",
                "_NormalizationPlan",
                "Normalization",
                "checked_sum",
                "checked_difference",
                "immutable_array",
            ),
        ),
        (_numeric, ("_checked",)),
        (
            np,
            (
                "array",
                "any",
                "add",
                "subtract",
                "repeat",
                "diff",
                "arange",
                "frombuffer",
                "zeros",
                "count_nonzero",
                "asarray",
                "isfinite",
                "empty",
            ),
        ),
        (CertificateBasis, ("__getattribute__", "__getattr__", "__dict__")),
        (
            OperationalBasis,
            ("__getattribute__", "__getattr__", "components", "factors"),
        ),
        (
            FactoredRows,
            ("__getattribute__", "__getattr__", "heads", "tail_columns", "tails"),
        ),
        (HeadRows, ("__getattribute__", "__getattr__", "count", "first", "codes")),
        (
            PackedHeads,
            ("__getattribute__", "__getattr__", "count", "offsets", "anchors"),
        ),
        (SparseValues, ("__getattribute__", "__getattr__", "canonical", "items")),
    )
    for name in names
    for original in (vars(owner).get(name),)
)


def _factored_original() -> bool:
    """Check current bindings before borrowing or applying a factored map."""
    return (
        vars(CoordinateMap).get("__call__") is _MAP_CALL
        and _MAP_CALL.__code__ is _MAP_CALL_CODE
        and vars(CoordinateMap).get("native_offer") is _NATIVE_CALL
        and _NATIVE_CALL.__code__ is _NATIVE_CALL_CODE
        and vars(CoordinateMap).get("_factored_offer") is _FACTORED_OFFER
        and _FACTORED_OFFER.__code__ is _FACTORED_OFFER_CODE
        and all(
            globals()[name] is original and original.__code__ is code
            for name, original, code in _FACTORED_ACTIONS
        )
        and _original()
        and _coordinates._opening_original is _OPENING_GUARD
        and _OPENING_GUARD.__code__ is _OPENING_GUARD_CODE
        and _OPENING_GUARD()
        and all(
            vars(owner).get(name) is original
            and (type(original) is not FunctionType or original.__code__ is code)
            for owner, name, original, code in _FACTORED_MEMBERS
        )
    )


def _issued_operational(
    basis: CertificateBasis,
) -> tuple[OperationalBasis | WitnessContext, _RetainedHeaders] | None:
    """Borrow only a literal producer's proof with a live original sample."""
    if type(basis) is not CertificateBasis:
        return None
    if (
        _cancelled._coordinate_action is _QUOTIENT_ACTION
        and _QUOTIENT_ACTION.__code__ is _QUOTIENT_ACTION_CODE
        and (quotient := _QUOTIENT_ACTION(basis)) is not None
    ):
        return quotient
    reader = vars(basis).get(_basis._GENERATED_RETAINED)
    if type(reader) is not FunctionType or (
        reader.__code__ is not _OPERATIONAL_CONSTRUCTION
        and reader.__code__ is not _FIT_CONSTRUCTION
    ):
        return None
    scope, _, _ = reader()
    issued = _basis._produced_retained_action(basis, scope[2](), basis_only=True)
    if issued is None:
        return None
    proof, headers = issued
    context = (
        proof
        if type(proof) is OperationalBasis
        else (proof.blocks[0].context if type(proof) is WitnessProof else None)
    )
    if type(context) is not OperationalBasis and type(context) is not WitnessContext:
        return None
    if type(context.factors) is not FactoredRows or (
        type(context.factors.heads) is not HeadRows
        and type(context.factors.heads) is not PackedHeads
    ):
        return None
    return context, headers


def _factored_plan(
    basis: CertificateBasis, proof: OperationalBasis | WitnessContext
) -> _direction._NormalizationPlan | None:
    """Reuse held component memberships in the original first-block gauge."""
    if not any(reference.size for reference in basis.references):
        return None  # The cancelled quotient keeps all heads and has no references.
    first, *later = (np.frombuffer(raw, dtype=np.intp) for raw in proof.components)
    return _direction._NormalizationPlan(first, tuple(later), basis.references)


class _NativePlan(NamedTuple):
    proof: OperationalBasis | WitnessContext
    headers: _RetainedHeaders
    normalization: _direction._NormalizationPlan | None
    packed: tuple[IndexArray, IndexArray] | None


def _packed_plan(
    proof: OperationalBasis | WitnessContext,
) -> tuple[IndexArray, IndexArray] | None:
    """Keep one immutable head/anchor incidence action, never column witnesses."""
    assert proof.factors is not None
    heads = proof.factors.heads
    if type(heads) is not PackedHeads:
        return None
    offsets = np.frombuffer(heads.offsets, dtype=np.intp)
    anchors = np.frombuffer(heads.anchors, dtype=np.intp)
    rows = np.repeat(np.arange(heads.count, dtype=np.intp), np.diff(offsets))
    # The producer already proved these immutable arrays. No rows or code scan
    # is repeated as effects/weights change, and the plan owns no live fit.
    return np.frombuffer(rows.tobytes(), dtype=np.intp), anchors


def _packed_coordinates(
    columns: tuple[IndexArray, ...],
    factors: FactoredRows,
    effects: tuple[FloatArray, ...],
    packed: tuple[IndexArray, IndexArray],
) -> tuple[FloatArray, ...]:
    """Project retained tails once, then add original anchor rows to the heads."""
    heads = cast(PackedHeads, factors.heads)
    later = np.asarray(factors.tail_columns, dtype=np.intp)
    coefficients = np.zeros(sum(np.count_nonzero(c >= 0) for c in columns) + 1)
    for column, effect in zip(columns, effects, strict=True):
        valid = column >= 0
        coefficients[column[valid]] = effect[valid]
    head_values = coefficients[: heads.count].copy()
    tail_values = coefficients[later]
    coefficients[: heads.count] = 0
    coefficients[later] = 0
    if np.any(coefficients):
        try:
            correction = np.asarray(
                [
                    sum(
                        coefficients[c] * (n / d)
                        for c, n, d in row.canonical()
                        if coefficients[c] != 0
                    )
                    for row in factors.tails
                ]
            )
        except OverflowError as error:
            raise FloatingPointError(str(error)) from error
        tail_values += correction
        coefficients[later] = -correction
        rows, anchors = packed
        np.add.at(head_values, rows, coefficients[anchors])
    coefficients.fill(0)
    coefficients[: heads.count] = head_values
    coefficients[later] = tail_values
    return tuple(coefficients[column] for column in columns)


def _factored_coordinates(
    basis: CertificateBasis, effects: tuple[FloatArray, ...], plan: _NativePlan
) -> FloatArray | None:
    """Normalize references before applying the retained tails and head anchors."""
    positions = basis.positions
    if len(effects) != len(positions) or any(
        type(value) is not np.ndarray
        or value.dtype != np.float64
        or value.shape != place.shape
        or not np.isfinite(value).all()
        for value, place in zip(effects, positions, strict=True)
    ):
        return None
    with np.errstate(all="raise"):
        normalized = (
            effects
            if plan.normalization is None
            else _direction._normalize_with_plan(plan.normalization, effects).effects
        )
        assert plan.proof.factors is not None
        canonical = (
            _coordinates._apply_reporting_rows(
                basis.columns, plan.proof.factors, normalized
            )
            if plan.packed is None
            else _packed_coordinates(
                basis.columns, plan.proof.factors, normalized, plan.packed
            )
        )
        alpha = np.empty(basis.n_kept)
        for place, values in zip(positions, canonical, strict=True):
            kept = place >= 0
            alpha[place[kept]] = values[kept]
    if not np.isfinite(alpha).all():
        return None
    return immutable_array(alpha)


class CoordinateMap:
    """The coordinate actions and their optional structural state for one basis."""

    def __init__(self, basis: CertificateBasis) -> None:
        self._basis = basis
        self._memo: _WitnessMemo | None = None
        self._native_plan: _NativePlan | None = None

    def __call__(
        self, basis: CertificateBasis, effects: tuple[FloatArray, ...]
    ) -> FloatArray:
        """Use one authenticated factored action, else the literal required map."""
        _, offered = _FACTORED_OFFER(self, basis, effects)
        return self._required(basis, effects) if offered is None else offered

    def _required(
        self, basis: CertificateBasis, effects: tuple[FloatArray, ...]
    ) -> FloatArray:
        """The unchanged scalar/memo realization, including failure chronology."""
        if basis is self._basis and type(effects) is tuple:
            try:
                memo = self._checked_memo(basis)
                if memo is not None:
                    return _ordered_coordinates(basis, effects, memo)
            except MemoryError:
                # Release optional storage before retrying the required action.
                self._memo = memo = None
        return _coordinates.coordinates(basis, effects)

    def native_offer(
        self, basis: CertificateBasis, effects: tuple[FloatArray, ...]
    ) -> FloatArray | None:
        """A numerical decline keeps the original grouped solve available."""
        supported, offered = _FACTORED_OFFER(self, basis, effects)
        return offered if supported else self(basis, effects)

    def _factored_offer(
        self, basis: CertificateBasis, effects: tuple[FloatArray, ...]
    ) -> tuple[bool, FloatArray | None]:
        """Share one plan across required and optional current-value actions."""
        try:
            issued = (
                _issued_operational(basis)
                if basis is self._basis
                and type(effects) is tuple
                and _factored_original()
                else None
            )
            if issued is not None:
                proof, headers = issued
                plan = self._native_plan
                if (
                    plan is None
                    or plan.proof is not proof
                    or plan.headers is not headers
                ):
                    plan = _NativePlan(
                        proof,
                        headers,
                        _factored_plan(basis, proof),
                        _packed_plan(proof),
                    )
                    self._native_plan = plan
                return True, _factored_coordinates(basis, effects, plan)
        except (ArithmeticError, MemoryError):
            # Local numeric products never mutate the retained plan or inputs.
            # Native callers keep grouped fallback; required callers replay the
            # literal action. Failed preparation retains no partial plan.
            self._native_plan = None
            return True, None
        return False, None

    def _checked_memo(self, basis: CertificateBasis) -> _WitnessMemo | None:
        """Re-read the producer and current immutable storage at every action."""
        if not _original():
            return None
        proof = _coordinates._operational_context(basis)
        if proof is None:
            return self._context_memo(basis)
        grouping = basis.grouping
        memo = self._memo
        if memo is not None:
            if (
                memo.proof is proof
                and memo.grouping is grouping
                and _basis._matching_retained_headers(basis, grouping, memo.headers)
            ):
                return memo
            return None
        headers = _basis._retained_headers(basis, grouping)
        if headers is None:
            return None
        memo = self._memo = _WitnessMemo(proof, grouping, headers)
        return memo

    def _context_memo(self, basis: CertificateBasis) -> _WitnessMemo | None:
        """Reuse the validated context only while its issued proof is still current."""
        issued = _issued_proof(basis)
        if issued is None:
            return None
        proof, headers = issued
        grouping = basis.grouping
        memo = self._memo
        if memo is not None:
            if (
                memo.proof is proof
                and memo.grouping is grouping
                and memo.headers is headers
            ):
                return memo
            return None
        context = _proof_context(basis, proof)
        if context is None:
            return None
        memo = self._memo = _WitnessMemo(context, grouping, headers, proof=proof)
        return memo


_MAP_CALL = CoordinateMap.__call__
_MAP_CALL_CODE = _MAP_CALL.__code__
_NATIVE_CALL = CoordinateMap.native_offer
_NATIVE_CALL_CODE = _NATIVE_CALL.__code__
_FACTORED_OFFER = CoordinateMap._factored_offer
_FACTORED_OFFER_CODE = _FACTORED_OFFER.__code__
_FACTORED_ACTIONS = tuple(
    (name, original, original.__code__)
    for name in (
        "_factored_plan",
        "_packed_plan",
        "_packed_coordinates",
        "_factored_coordinates",
        "_issued_operational",
    )
    for original in (globals()[name],)
)
