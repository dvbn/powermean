"""Value binding of the new full-joint root path before retained detachment.

Only root candidates pay this admission cost.  These are the canonical start,
metric and observed-geometry routines, not another optimizer or a second metric.
The actual factor/solve work of this necessary binding is returned to the receipt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace

import numpy as np

from powermean.data.sample_fe_state import same_bits
from powermean.fe.admission_records import AdmissionWork, WorkLog
from powermean.fe.certificate_basis import owned_basis
from powermean.solve.absorbed_certificate import (
    FEPointCertificate,
    _geometry,
    failed_gates,
    mixed_retry_eligible,
)
from powermean.solve.absorbed_certificate_geometry import FEGeometry
from powermean.solve.absorbed_certificate_point import WorkStep
from powermean.solve.absorbed_certificate_scale import (
    FEScaleInput,
    FEScaleResult,
    admitted_scale,
)
from powermean.solve.absorbed_certificate_sparse import (
    SparseMeasures,
    merit_bytes,
    sparse_measures,
)
from powermean.solve.absorbed_dense_factor import live_siblings
from powermean.solve.absorbed_root import (
    convex_start,
    merit_at_start,
    point_at,
    summary_of,
)
from powermean.solve.absorbed_root_records import (
    AbsorbedRootCandidate,
    MeritFactor,
    RootPoint,
)
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.reported import CoefficientCheck, coefficient_check

UNBOUND = "the root history, start, merit or observed evidence is not bound"

# Elements per buffered chunk of the in-place comparison (512 KiB of float64).
_CHUNK = 1 << 16


class _Bits:
    """An array compared by its C-order bytes without copying them.

    Equal exactly when ``tobytes(order="C")`` of the two arrays is equal, given
    their equal ``dtype.str`` and shape (compared beside it in :func:`_value`).
    Numeric and Boolean elements of 1, 2, 4 or 8 bytes are compared as unsigned
    integers of their width in bounded buffered chunks, in any memory layout; any
    other dtype compares its bytes.  The replayed merit factor is a Fortran array
    of 8 r^2 bytes: its byte copy for the comparison is not formed.
    """

    __slots__ = ("array",)
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __eq__(self, other: object) -> bool:
        if type(other) is not _Bits:
            return NotImplemented
        a, b = self.array, other.array
        if a.dtype.str != b.dtype.str or a.shape != b.shape:
            return False
        kind = a.dtype
        if kind.kind not in "biuf" or kind.itemsize not in (1, 2, 4, 8):
            return a.tobytes(order="C") == b.tobytes(order="C")
        if not a.size:
            return True
        unsigned = np.dtype(f"u{kind.itemsize}")
        pairs = np.nditer(
            [a.view(unsigned), b.view(unsigned)],
            flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=[["readonly"], ["readonly"]],
            order="C",
            buffersize=_CHUNK,
        )
        return all(bool(np.array_equal(x, y)) for x, y in pairs)


def _value(value: object) -> object:
    """Detach private numerical records for exact same-host value comparisons."""
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, _Bits(value)
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, Mapping):
        return tuple((key, _value(item)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(_value(item) for item in value)
    if isinstance(value, list):
        return list, tuple(_value(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return type(value), tuple(
            (field.name, _value(getattr(value, field.name))) for field in fields(value)
        )
    if value is None or isinstance(value, str | bool | int | bytes):
        return value
    raise TypeError("unsupported private root binding value")


def _start(candidate: AbsorbedRootCandidate) -> None:
    """Bind full coordinates to caller slopes or the admitted native convex point."""
    sample, init = candidate.sample, candidate.initializer
    basis = owned_basis(sample)
    if init.history is not None:
        if init.history.candidate is not init.candidate:
            raise ValueError(UNBOUND)
        expected, gap = convex_start(sample, basis, init.history)
    else:
        given = candidate.start
        if given is None:
            raise ValueError(UNBOUND)
        try:
            gamma = np.concatenate([given.view(), np.zeros(basis.n_kept)])
            expected = point_at(sample, basis, gamma)
        except FloatingPointError:
            expected = None
        gap = None
    if _value(gap) != _value(init.gap) or _value(expected) != _value(init.point):
        raise ValueError(UNBOUND)


def _selected(candidate: AbsorbedRootCandidate) -> None:
    """Bind selected normalized coordinates to the retained target attempt."""
    if not candidate.stages:
        return
    target = candidate.target_stage
    if target is None:
        raise ValueError(UNBOUND)
    stage = candidate.stages[target]
    gamma = stage.attempts[stage.retained].point
    try:
        expected: RootPoint = point_at(
            candidate.sample, owned_basis(candidate.sample), gamma, normalized=True
        )
    except FloatingPointError:
        if candidate.point is not None:
            raise ValueError(UNBOUND) from None
        return
    if candidate.point is None:
        raise ValueError(UNBOUND)
    if not same_bits(expected.gamma, candidate.point.gamma):
        raise ValueError(UNBOUND)
    if _value(expected) != _value(candidate.point):
        raise ValueError(UNBOUND)


def _bound_retry_coefficients(
    cert: FEPointCertificate,
    geometry: FEGeometry,
    measures: SparseMeasures,
    scale: FEScaleResult,
) -> CoefficientCheck:
    """Check chart binding before deriving its coefficient gate."""
    order = cert.point.sample.order_scale
    if order is None or measures.slope_map is None or measures.correction is None:
        raise ValueError(UNBOUND)
    expected = FEScaleInput(geometry, scale.input.request, order, measures.slope_map)
    if expected.binding != scale.input.binding:
        raise ValueError(UNBOUND)
    reported = admitted_scale(scale, scale.input).evidence.reported
    return coefficient_check(
        reported.corrections(measures.correction[: geometry.n_slopes]),
        reported.standard_errors,
        cert.controls.coef_tol,
    )


def _check_retry_origin(cert: FEPointCertificate, steps: list[WorkStep]) -> None:
    """Validate the ordinary chart and why its compensated retry was eligible."""
    origin, retained = cert._mixed_retry_scale, cert._scale
    if (
        type(origin) is not FEScaleResult
        or type(retained) is not FEScaleResult
        or origin.input.request is not retained.input.request
        or cert.rows is None
    ):
        raise ValueError(UNBOUND)
    geometry = _geometry(cert.point, cert.rows, cert.basis, steps)
    if isinstance(geometry, str):
        raise ValueError(UNBOUND)
    measures = sparse_measures(geometry, cert.controls.rcond_min, merit=cert.merit)
    steps.extend(measures.steps())
    coefficients = _bound_retry_coefficients(cert, geometry, measures, origin)
    prior = replace(
        cert, geometry=geometry, measures=measures, coefficients=coefficients
    )
    prior = replace(prior, secondary=failed_gates(prior, cert.controls.tol_secondary))
    if not mixed_retry_eligible(prior):
        raise ValueError(UNBOUND)


def _check_compensated_result(
    cert: FEPointCertificate, geometry: FEGeometry, measures: SparseMeasures
) -> None:
    """Derive the selected gate from the reconstructed chart's own scale."""
    scale = cert._scale
    assert type(scale) is FEScaleResult  # Checked with the ordinary chart.
    check = _bound_retry_coefficients(cert, geometry, measures, scale)
    bound = replace(cert, geometry=geometry, measures=measures, coefficients=check)
    if _value(check) != _value(cert.coefficients) or failed_gates(
        bound, bound.controls.tol_secondary
    ):
        raise ValueError(UNBOUND)


def _same_geometry_value(rebuilt: object, retained: object) -> bool:
    """Compare exact values after optional release of scaled partitions."""
    if (
        type(rebuilt) is CompactMatrix
        and type(retained) is CompactMatrix
        and not retained._working
    ):
        rebuilt = rebuilt.detached()
    return _value(rebuilt) == _value(retained)


def _observed(cert: FEPointCertificate, steps: list[WorkStep]) -> None:
    """Rebind full geometry, actual bread, correction and W by canonical routines."""
    rows = cert.rows
    if rows is None:
        if (
            cert.geometry is not None
            or cert.measures is not None
            or cert._mixed_retry_scale is not None
        ):
            raise ValueError(UNBOUND)
        return
    actual = cert.geometry
    if actual is not None and type(actual) is not FEGeometry:
        raise ValueError(UNBOUND)
    compensated = actual is not None and actual.compensated_mixed
    if type(compensated) is not bool or compensated != (
        cert._mixed_retry_scale is not None
    ):
        raise ValueError(UNBOUND)
    if compensated:
        _check_retry_origin(cert, steps)
    fresh = _geometry(cert.point, rows, cert.basis, steps, compensated=compensated)
    if isinstance(fresh, str):
        if cert.geometry is not None or cert.measures is not None:
            raise ValueError(UNBOUND)
        return
    if type(actual) is not FEGeometry:
        raise ValueError(UNBOUND)
    names = (
        "support",
        "design",
        "moment",
        "hessian",
        "scale",
        "ordinary",
        "norm",
        "curvature",
        "refusal",
        "compensated_mixed",
    )
    if any(
        not _same_geometry_value(getattr(fresh, n), getattr(actual, n)) for n in names
    ):
        raise ValueError(UNBOUND)
    measured = sparse_measures(fresh, cert.controls.rcond_min, merit=cert.merit)
    steps.extend(measured.steps())
    if _value(measured) != _value(cert.measures):
        raise ValueError(UNBOUND)
    if compensated:
        _check_compensated_result(cert, fresh, measured)


# Resource provenance of a batched merit factor: the ledger at the moment it
# was formed, not part of its numerical value.
LEDGER_FIELDS = frozenset(
    {
        "dense_workspace_bytes",
        "dense_workspace_sibling_bytes",
        "dense_workspace_allowance",
    }
)


def merit_value(merit: object) -> object:
    """:func:`_value` of a merit with its factor record's ledger fields removed.

    The binding replay forms the merit while the candidate's merit is alive and
    debits it, so the two records differ only in these fields whenever they
    share a producer (:func:`replay_allowance`).
    """
    if not isinstance(merit, MeritFactor):
        return _value(merit)
    record = merit.record
    call = record.call
    if call is not None:
        call = {key: item for key, item in call.items() if key not in LEDGER_FIELDS}
    items = []
    for field in fields(merit):
        item = getattr(merit, field.name)
        if field.name == "record":
            item = replace(record, call=call)
        items.append((field.name, _value(item)))
    return type(merit), tuple(items)


def replay_allowance(merit: object, live: int) -> int | None:
    """The routing allowance that keeps the binding replay on the solve's producer.

    The solve formed its merit with no live sibling; the replay forms it while
    that merit (``live`` bytes) is alive and debits it. Only the batched dense
    producer reads the ledger: if the solve's merit used it and its ledger plus
    ``live`` exceeds the allowance it was admitted under, the replay would move
    to another producer and could not reproduce the merit. The replay then runs
    under the allowance equal to its debited ledger, so that both stages end on
    the producer the solve admitted, and its record shows that ledger. None
    otherwise (the replay's own ledger decides, and it decides as the solve did:
    a debit cannot move a sparse or full route onto the dense producer).
    """
    if not isinstance(merit, MeritFactor) or not live:
        return None
    call = merit.record.call or {}
    first = call.get("dense_workspace_bytes")
    allowed = call.get("dense_workspace_allowance")
    if not isinstance(first, int) or not isinstance(allowed, int) or not first:
        return None
    siblings = call.get("dense_workspace_sibling_bytes", 0)
    needed = first - (siblings if isinstance(siblings, int) else 0) + int(live)
    return needed if needed > allowed else None


def bind_root(
    candidate: AbsorbedRootCandidate, cert: FEPointCertificate | None
) -> tuple[AdmissionWork, tuple[WorkStep, ...]]:
    """Bind a root's actual start, fixed metric and selected numerical evidence.

    The merit is re-formed while the candidate's merit is alive, and every
    ledger formed there debits it (``live_siblings``). The replay is compared
    by value with the candidate's merit except for the resource provenance of
    its factor record (:func:`merit_value`); when the debit would move it off
    the producer the solve admitted, it runs under the allowance of its debited
    ledger (:func:`replay_allowance`), so a debit never ends a fit. The replayed
    merit is released once compared, before the observed-evidence replay, which
    runs in the solve's scope (``live_siblings`` of the merit) so that its
    records equal the solve's records.
    """
    _start(candidate)
    _selected(candidate)
    work = WorkLog()
    steps: list[WorkStep] = []
    first = candidate.merit
    live = merit_bytes(first) if type(first) is MeritFactor else 0
    with live_siblings(live):
        metric, reason, text = merit_at_start(
            candidate.sample,
            candidate.root_options,
            candidate.initializer,
            work=work,
            allowance=replay_allowance(first, live),
        )
    if merit_value(metric) != merit_value(first):
        raise ValueError(UNBOUND)
    if metric is None:
        if (
            candidate.stages
            or candidate.reason != reason
            or candidate.merit_reason != text
        ):
            raise ValueError(UNBOUND)
    elif candidate.merit_reason:
        raise ValueError(UNBOUND)
    # Only the comparisons above read the replayed merit: release its factor
    # (8 r^2 for a dense block merit) before the observed-evidence replay.
    del metric
    if cert is not None:
        if cert.merit is not candidate.merit:
            raise ValueError(UNBOUND)
        merit = candidate.merit
        live = merit_bytes(merit) if type(merit) is MeritFactor else 0
        with live_siblings(live):
            _observed(cert, steps)
        target = candidate.target_stage
        if target is None or _value(summary_of(cert)) != _value(
            candidate.stages[target].summary
        ):
            raise ValueError(UNBOUND)
    return work.snapshot(), tuple(steps)
