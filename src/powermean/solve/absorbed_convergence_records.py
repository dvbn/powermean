"""Fresh joint-FE convergence and the inference actually requested at its point."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from powermean.fe.certificate_basis import CertificateBasis
    from powermean.model.order_scale import OrderScale
    from powermean.model.rows import RowEvaluation
    from powermean.model.variance import FloatArray
    from powermean.solve.absorbed_certificate_point import (
        AdmittedPoint,
        EffectEquations,
        FreshRows,
        WorkStep,
    )
    from powermean.solve.absorbed_scale_details import FEScaleDetails
    from powermean.solve.absorbed_scale_records import CovarianceRecord
    from powermean.solve.absorbed_scale_request import CovarianceRequest
    from powermean.solve.convergence import ConvergenceCheck
    from powermean.solve.compact_assembly import JointLayout
    from powermean.solve.reported import ReportedScale
    from powermean.solve.joint_newton_check import JointNewtonCheck
    from powermean.solve.warm_joint_native import NativeProjection


class _InferenceReceipt:
    """Private producer data, not a dataclass payload a caller can reconstruct."""

    __slots__ = ("_fields", "_graph")

    _fields: tuple[object, ...]
    _graph: tuple[tuple[object, object], ...] | None

    def __new__(cls) -> _InferenceReceipt:
        raise TypeError("inference receipts are issued by the numerical producer")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("inference receipts are read-only")


@dataclass(frozen=True, eq=False)
class FERequestedInference:
    """A single covariance request bound to its selected point and fresh rows."""

    point: AdmittedPoint
    basis: CertificateBasis
    rows: FreshRows
    request: CovarianceRequest
    order: OrderScale
    covariance: CovarianceRecord
    reported: ReportedScale
    details: FEScaleDetails | None
    influence: FloatArray | None
    _products: _InferenceReceipt | None = field(default=None, repr=False)

    def _matches_products(self) -> bool:
        """An imported copy must still carry the producer's original products."""
        current = _inference_products(self)
        return (
            type(self._products) is _InferenceReceipt
            and len(self._products._fields) == len(current)
            and all(a is b for a, b in zip(self._products._fields, current, strict=True))
            and _matching_inference_graph(self, self._products._graph)
        )


def _inference_products(inference: FERequestedInference) -> tuple[object, ...]:
    return (
        inference.point, inference.basis, inference.rows, inference.request,
        inference.order, inference.covariance, inference.reported,
        inference.details, inference.influence,
    )


def _inference_graph(
    inference: FERequestedInference,
) -> tuple[tuple[object, object], ...] | None:
    """Bind output wrappers and existing immutable-array headers without data scans.

    Work scales with diagnostic/component records, not observations. Arrays are
    leaves, as are immutable storage tuples; no properties materialize their data.
    The same header check already protects the fit's positive-support memo.
    """
    from powermean.fe.certificate_basis import _frozen, _layout

    pending = [inference.covariance, inference.reported, inference.details, inference.influence]
    seen: set[int] = set()
    graph: list[tuple[object, object]] = []
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            if not _frozen(value):
                return None
            graph.append((value, _layout(value)))
        else:
            graph.append((value, None))
            if is_dataclass(value) and not isinstance(value, type):
                pending.extend(getattr(value, member.name) for member in fields(value))
            elif type(value) is tuple:
                pending.extend(value)
            elif type(value) is dict or isinstance(value, MappingProxyType):
                for key, item in value.items():
                    pending.extend((key, item))
    return tuple(graph)


def _matching_inference_graph(
    inference: FERequestedInference, original: tuple[tuple[object, object], ...] | None,
) -> bool:
    current = _inference_graph(inference)
    return (
        original is not None and current is not None and len(original) == len(current)
        and all(a is b and left == right
                for (a, left), (b, right) in zip(original, current, strict=True))
    )


def _issued_inference(inference: FERequestedInference) -> FERequestedInference:
    """Bind completed inference once at its actual numerical producer.

    Constructors and dataclass copies do not issue this receipt. A copy can keep
    the original immutable payload, but cannot splice in another fit's products.
    Ordinary internal admission already consumes its own provider directly.
    """
    if type(inference) is not FERequestedInference or inference._products is not None:
        raise ValueError("requested inference products must be issued once")
    receipt = object.__new__(_InferenceReceipt)
    object.__setattr__(receipt, "_fields", _inference_products(inference))
    object.__setattr__(receipt, "_graph", _inference_graph(inference))
    object.__setattr__(inference, "_products", receipt)
    return inference


@dataclass(frozen=True, eq=False)
class FEConvergencePoint:
    """Native convergence, fresh equations, and optional requested inference."""

    check: ConvergenceCheck
    point: AdmittedPoint
    basis: CertificateBasis
    rows: FreshRows | None
    effects: EffectEquations | None
    work: tuple[WorkStep, ...]
    evaluation: RowEvaluation | None = None
    inference: FERequestedInference | None = None
    inference_error: str | None = None
    unusable_coefficients: tuple[str, ...] = ()
    newton: JointNewtonCheck | None = None
    _native: NativeProjection | None = None
    _score: FloatArray | None = None
    _layout: JointLayout | None = None

    @property
    def saturated(self) -> bool:
        """Whether the joint dimension equals the admitted row count."""
        return self.rows is not None and self.point.sample.count == (
            self.point.n_slopes + self.basis.n_kept
        )

    @property
    def accepted(self) -> bool:
        """Whether convergence and its applicable requested inference succeeded."""
        return (
            self.check.accepted
            and self.rows is not None
            and (self.effects is not None or self.point.kind == "iols")
            and self.inference_error is None
            and (
                self.inference is not None or not self.point.n_slopes or self.saturated
            )
        )

    @property
    def status(self) -> str:
        """Report the native/fresh result or the requested inference failure."""
        if not self.check.accepted:
            return self.check.status
        return "converged" if self.accepted else "solver_error"
