"""Residuals of the ordinary log equation evaluated from the stored outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import Literal

import numpy as np

from powermean.model.compensated import _accurate_matmul
from powermean.fe._cancel_storage import FloatStorage
from powermean.model.log_exact import ExactLogOrigin, exact_log_origin, offset_origin
from powermean.model.log_normal import LogNormal, log_normal
from powermean.model.variance import FloatArray

# ln(2) split at the nearest binary64 number. The low part retains the bits
# needed when subtracting a large power-of-two exponent from the fitted index.
_LOG2_HI = float.fromhex("0x1.62e42fefa39efp-1")
_LOG2_LO = float.fromhex("0x1.abc9e3b39803fp-56")


@lru_cache(maxsize=2)
def _log_table(first: int, last: int, denominator: int) -> tuple[FloatArray, FloatArray]:
    """High and low parts of logs of the exact dyadic reduction points."""
    with localcontext(Context(prec=74)):
        logs = [(Decimal(i) / denominator).ln() for i in range(first, last + 1)]
        high = np.array([float(value) for value in logs])
        low = np.array([
            float(value - Decimal.from_float(h))
            for value, h in zip(logs, high, strict=True)
        ])
    high.flags.writeable = low.flags.writeable = False
    return high, low


def _log_terms(y: FloatArray) -> tuple[FloatArray, ...]:
    """Reduce m to two dyadic factors and a remainder by the atanh identity."""
    mantissa, exponent = np.frexp(y)
    first = np.rint(mantissa * 256).astype(np.intp)
    coarse = first / 256
    second = np.rint((mantissa / coarse) * 65536).astype(np.intp)
    # The first factor is >= 1/2 and within 1/512 of the mantissa.
    # The second lies in [1-1/256, 1+1/256]. Their product is exact.
    pivot = coarse * (second / 65536)
    gap = mantissa - pivot
    den = mantissa + pivot
    split = den - mantissa
    den_low = (mantissa - (den - split)) + (pivot - split)
    t = gap / den
    # Recover the division remainder using the low bits of t * den.
    product = t * den
    ct, cd = 134217729.0 * t, 134217729.0 * den
    th, dh = ct - (ct - t), cd - (cd - den)
    tl, dl = t - th, den - dh
    low_product = ((th * dh - product) + th * dl + tl * dh) + tl * dl
    t_low = ((gap - product) - low_product - t * den_low) / den
    # |t| < 4e-6. The first omitted term of 2 atanh(t) is below 5e-39.
    squared = t * t
    tail = 2 * t_low + 2 * t * squared * (1 / 3 + squared / 5)
    h1, l1 = _log_table(128, 256, 256)
    h2, l2 = _log_table(65280, 65792, 65536)
    return (
        exponent, exponent, h1[first - 128], l1[first - 128],
        h2[second - 65280], l2[second - 65280], 2 * t, tail,
    )


def _exact_net(y: float, offset: float) -> float:
    """Round log(y) - offset from enclosing Decimal bounds."""
    if y == 1:
        return -offset
    return _exact_difference(y, Fraction(offset))


def log_ratio(y: FloatArray, exposure: FloatArray) -> FloatArray:
    """Form log(y/e) from positive stored numbers, even if y/e is out of range."""
    numerator, high = np.frexp(y)
    denominator, low = np.frexp(exposure)
    difference = (high - low) * _LOG2_HI
    with np.errstate(under="ignore"):
        close = (y >= exposure * .5) & (exposure >= y * .5)
        difference[close] = np.log1p((y[close] - exposure[close]) / exposure[close])
    other = ~close
    difference[other] += np.log1p((numerator[other] - denominator[other]) / denominator[other])
    return difference


def _exact_difference(y: float, eta: Fraction, exposure: float = 1.) -> float:
    """Enclose log(y/e) minus an exact rational affine index."""
    if y == exposure:
        try:
            return float(-eta)
        except OverflowError as exc:
            raise FloatingPointError("the log residual is not representable") from exc
    # Decimal.ln rounds to nearest. Enclose that value and the exact dyadic
    # index before rounding the difference to binary64. Cancellation may
    # require additional digits, including for subnormal residuals.
    num, den = Decimal(eta.numerator), Decimal(eta.denominator)
    outcome, divisor = Decimal.from_float(y), Decimal.from_float(exposure)
    with localcontext(Context(prec=64)) as context:
        while True:
            log_y = outcome.ln()
            lower_log, upper_log = log_y.next_minus(), log_y.next_plus()
            if exposure != 1.:
                log_e = divisor.ln()
                context.rounding = ROUND_FLOOR
                lower_log -= log_e.next_plus()
                context.rounding = ROUND_CEILING
                upper_log -= log_e.next_minus()
            context.rounding = ROUND_CEILING
            upper_shift = num / den
            context.rounding = ROUND_FLOOR
            lower_shift = num / den
            lower = float(lower_log - upper_shift)
            context.rounding = ROUND_CEILING
            upper = float(upper_log - lower_shift)
            if lower == upper:
                return lower
            context.prec *= 2


@dataclass(frozen=True, eq=False)
class AffinePoint:
    """Exact scaled-to-reported map and a bounded binary64 expansion for rows."""

    exact: tuple[Fraction, ...]
    high: FloatArray
    low: FloatArray
    tail_bound: float

    @classmethod
    def of(cls, values: tuple[Fraction, ...]) -> AffinePoint:
        """Bound the omitted coefficient terms in one-norm."""
        try:
            high = np.array([float(value) for value in values])
        except OverflowError as error:
            raise FloatingPointError("a reported log coefficient exceeds float64") from error
        remainders = tuple(v - Fraction(h) for v, h in zip(values, high, strict=True))
        low = np.array([float(value) for value in remainders])
        tail = sum(abs(value - Fraction(l)) for value, l in zip(remainders, low, strict=True))
        bound = float(np.nextafter(float(tail), np.inf)) if tail else 0.0
        return cls(values, high, low, bound)

    def index(self, row: FloatArray, offset: float) -> Fraction:
        """The unrounded affine index in the original design."""
        return Fraction(offset) + sum(
            Fraction(value) * beta for value, beta in zip(row, self.exact, strict=True)
        )

    def error_bound(self, design: FloatArray) -> FloatArray:
        """Bound the contribution of all coefficient tails to each row."""
        with np.errstate(over="ignore", under="ignore"):
            return np.nextafter(np.max(np.abs(design), axis=1) * self.tail_bound, np.inf)


def original_residual(
    y: FloatArray, offset: FloatArray, design: FloatArray | None = None, *,
    point: AffinePoint | None = None, exposure: FloatArray | None = None,
) -> FloatArray:
    """Evaluate the residual from the stored outcome, offset and affine point."""
    parts = () if point is None else (point.high, point.low)
    log_coefficients = np.array([_LOG2_HI, _LOG2_LO, 1., 1., 1., 1., 1., 1.])
    coefficients = (log_coefficients,) if exposure is None else (log_coefficients, -log_coefficients)
    weights = np.concatenate((*coefficients, [-1.],
                              *(-part for part in parts)))[:, None]
    batch = max(1, 65536 // len(weights))
    # Sharing an input pair is common for rounded observations and offsets.
    # Keep the cache local to this calculation and bound its size.
    exact_net = lru_cache(maxsize=256)(_exact_net)
    out = np.empty_like(y, dtype=np.float64)
    for start in range(0, len(y), batch):
        sl = slice(start, start + batch)
        columns = () if design is None else (design[sl],) * len(parts)
        logs = _log_terms(y[sl])
        if exposure is not None:
            logs += _log_terms(exposure[sl])
        terms = np.column_stack((*logs, offset[sl], *columns))
        with np.errstate(all="ignore"):
            product = _accurate_matmul(terms, weights)
        if product is None:
            uncertain = np.arange(len(terms))
        else:
            residual, bound = product
            out[sl] = residual[:, 0]
            # A small remainder can lose many digits in the final contraction.
            # Use the original numbers for rows outside the half-precision bound.
            # This chooses arithmetic only; fit acceptance uses its own controls.
            # The two tabulated log remainders are below one epsilon and
            # |t| < 4e-6. Allow 64 epsilon-squared for rounding these small
            # log components in addition to the contraction's own bound.
            radius = bound[:, 0] + 64 * len(coefficients) * np.finfo(float).eps**2
            if point is not None and point.tail_bound:
                assert design is not None
                radius += point.error_bound(design[sl])
            reliable = np.isfinite(out[sl]) & (
                radius <= np.sqrt(np.finfo(float).eps) * np.abs(out[sl])
            )
            uncertain = np.flatnonzero(~reliable)
        for j in uncertain:
            i = start + j
            if design is None and exposure is None:
                out[i] = exact_net(y[i], offset[i])
            else:
                if design is None:
                    eta = Fraction(offset[i])
                else:
                    assert point is not None
                    eta = point.index(design[i], offset[i])
                out[i] = _exact_difference(y[i], eta, 1. if exposure is None else exposure[i])
    return out


def _affine(row: FloatArray, offset: float, parts: tuple[FloatArray, ...]) -> Fraction:
    return Fraction(offset) + sum(
        Fraction(x) * Fraction(b) for part in parts for x, b in zip(row, part, strict=True)
    )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LogDisplacement:
    """Immutable original log-OLS rows and a solver anchor checked on those rows."""

    _outcome: FloatStorage
    _offset: FloatStorage
    _design: FloatStorage
    _anchor: FloatStorage
    _scale: FloatStorage
    _exposure: FloatStorage | None
    exact_origin: ExactLogOrigin | None
    origin_scope: Literal["equation", "active", "response", "offset", "reference", "least_squares"] | None
    normal: LogNormal | None = field(repr=False)
    _last_residual: tuple[FloatStorage, FloatStorage] | None = field(repr=False)

    def __init__(
        self, outcome: FloatArray, offset: FloatArray, design: FloatArray,
        anchor: FloatArray, scale: FloatArray, *, check_exact: bool = False,
        exposure: FloatArray | None = None, remove_offset: bool = False,
        precision_weights: FloatArray | None = None,
    ) -> None:
        from powermean.data.numeric_fit import _floats

        n, k = design.shape
        if (outcome.shape != (n,) or offset.shape != (n,) or
                anchor.shape != (k,) or scale.shape != (k,)):
            raise ValueError("the log displacement must align with the original rows and columns")
        for name, values in (("_outcome", outcome), ("_offset", offset), ("_design", design),
                             ("_anchor", anchor), ("_scale", scale)):
            stored = _floats(np.asarray(values, dtype=np.float64))
            if not np.isfinite(stored.view()).all():
                raise ValueError("the log displacement must be finite")
            object.__setattr__(self, name, stored)
        if np.any(self.outcome <= 0) or np.any(self.scale <= 0):
            raise ValueError("the original log outcomes and column scales must be positive")
        stored_exposure = None if exposure is None else _floats(np.asarray(exposure, dtype=np.float64))
        if stored_exposure is not None and (
            stored_exposure.shape != (n,) or not np.all(np.isfinite(stored_exposure.view()) & (stored_exposure.view() > 0))
        ):
            raise ValueError("the original exposures must be finite and positive on the same rows")
        object.__setattr__(self, "_exposure", stored_exposure)
        scope: Literal["equation", "active", "response", "offset", "reference", "least_squares"] | None = None
        origin = None
        normal = None
        if precision_weights is not None:
            weights = np.asarray(precision_weights, dtype=np.float64)
            if weights.shape != (n,) or not np.all(np.isfinite(weights) & (weights >= 0.)):
                raise ValueError("precision weights must be finite and align with the original rows")
            normal = log_normal(self.design, self.outcome, self.offset, weights, exposure=self.exposure)
            if normal is not None:
                origin = normal.origin
                scope = "least_squares"
        elif remove_offset:
            found = offset_origin(self.design, self.offset)
            if found is not None:
                origin, verified = found
                scope = "offset" if verified else "reference"
        elif check_exact:
            origin = exact_log_origin(self.design, self.outcome, self.offset, exposure=self.exposure)
            scope = "equation"
            if (
                origin is None and np.all(self.outcome == self.outcome[0])
                and 0. < np.max(np.abs(self.offset)) <= abs(np.spacing(np.log(self.outcome[0])))
            ):
                # A common response level can be removed before fitting tiny
                # offsets even if those offsets are not themselves affine.
                origin = exact_log_origin(self.design, self.outcome, np.zeros(n), exposure=self.exposure)
                scope = "response"
            if origin is None:
                active = np.any(self.design != 0, axis=1)
                if not active.all() and active.any():
                    e = self.exposure
                    origin = exact_log_origin(
                        self.design[active], self.outcome[active], self.offset[active],
                        exposure=None if e is None else e[active],
                    )
                    scope = "active"
        if origin is not None:
            try:
                scaled = np.array([float(b * Fraction(s)) for b,s in zip(origin.reported,self.scale,strict=True)])
            except OverflowError:
                # The exact origin is still available in reported coordinates.
                pass
            else:
                object.__setattr__(self, "_anchor", FloatStorage.store(scaled))
        object.__setattr__(self, "exact_origin", origin)
        object.__setattr__(self, "origin_scope", None if origin is None else scope)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "_last_residual", None)

    @property
    def outcome(self) -> FloatArray:
        return self._outcome.view()

    @property
    def offset(self) -> FloatArray:
        return self._offset.view()

    @property
    def exposure(self) -> FloatArray | None:
        return None if self._exposure is None else self._exposure.view()

    @property
    def design(self) -> FloatArray:
        return self._design.view()

    @property
    def anchor(self) -> FloatArray:
        return self._anchor.view()

    @property
    def scale(self) -> FloatArray:
        return self._scale.view()

    def point(self, displacement: FloatArray) -> AffinePoint:
        """Keep scale division exact even when the slope has no finite binary expansion."""
        if self.exact_origin is not None:
            return AffinePoint.of(tuple(
                b + Fraction(d) / Fraction(s)
                for b, d, s in zip(self.exact_origin.reported, displacement, self.scale, strict=True)
            ))
        return AffinePoint.of(tuple(
            (Fraction(anchor) + Fraction(delta)) / Fraction(scale)
            for anchor, delta, scale in zip(self.anchor, displacement, self.scale, strict=True)
        ))

    def reported(self, displacement: FloatArray) -> tuple[FloatArray, FloatArray]:
        point = self.point(displacement)
        return point.high, point.low

    def residual(self, displacement: FloatArray) -> FloatArray:
        """Reuse the original-row residual only at the identical immutable point."""
        values = np.asarray(displacement, dtype=np.float64)
        if values.shape != self._anchor.shape:
            raise ValueError("the displacement must match the anchor")
        if self.normal is not None and not np.any(values):
            return self.normal.residual.view()
        key = FloatStorage.store(values)
        last = self._last_residual
        if last is not None and last[0] == key:
            return last[1].view()
        # The candidate, certificate and handoff need the same row vector.
        # Keep one per chart. Publishing the immutable pair in one assignment
        # lets independent readers use different displacements concurrently.
        rows = FloatStorage.store(self._original_residual(key.view()))
        object.__setattr__(self, "_last_residual", (key, rows))
        return rows.view()

    def _original_residual(self, displacement: FloatArray) -> FloatArray:
        scope = self.origin_scope
        if scope in (None, "reference", "least_squares"):
            return original_residual(
                self.outcome, self.offset, self.design, point=self.point(displacement), exposure=self.exposure,
            )
        n = len(self.outcome)
        if scope == "equation" and not np.any(displacement):
            return np.zeros(n)
        # Evaluate the remaining terms after removing exactly the part in span(X).
        outcome = self.outcome if scope == "offset" else np.ones(n)
        exposure = self.exposure if scope == "offset" else None
        offset = self.offset if scope == "response" else np.zeros(n)
        step = AffinePoint.of(tuple(
            Fraction(d) / Fraction(s) for d, s in zip(displacement, self.scale, strict=True)
        ))
        residual = original_residual(outcome, offset, self.design, point=step, exposure=exposure)
        if scope == "active":
            # These rows have zero slope contributions. Their original
            # residuals and sample positions remain part of the fit.
            inactive = ~np.any(self.design != 0, axis=1)
            e = self.exposure
            residual[inactive] = original_residual(
                self.outcome[inactive], self.offset[inactive],
                exposure=None if e is None else e[inactive],
            )
        return residual


def _exact_mean(eta: Fraction, exposure: float = 1.) -> float:
    """Round the scaled exponential at a range boundary or an uncertain sum."""
    if eta < -1500 or eta > 1500:
        raise FloatingPointError("a fitted power mean is not representable in float64")
    # The exact index is dyadic. Bound its Decimal division outwards, then
    # enclose each nearest-rounded exponential by adjacent Decimal values.
    with localcontext(Context(prec=48)) as context:
        numerator, denominator = Decimal(eta.numerator), Decimal(eta.denominator)
        scale = Decimal.from_float(exposure)
        while True:
            context.rounding = ROUND_FLOOR
            lower = scale * (numerator / denominator).exp().next_minus()
            context.rounding = ROUND_CEILING
            upper = scale * (numerator / denominator).exp().next_plus()
            a, b = float(lower), float(upper)
            if a == b:
                if a == 0 or not np.isfinite(a):
                    raise FloatingPointError("a fitted power mean is not representable in float64")
                return a
            context.prec *= 2


def fitted_means(
    design: FloatArray, offset: FloatArray, *parts: FloatArray,
    point: AffinePoint | None = None, exposure: FloatArray | None = None,
) -> FloatArray:
    """Exponentiate the affine index without rounding away its small terms."""
    if point is not None:
        parts = (point.high, point.low)
    result = np.full(offset.shape, np.nan)
    coefficients = np.concatenate((*parts, [1.0, -_LOG2_HI, -_LOG2_LO]))[:, None]
    block = max(1, 65536 // coefficients.size)
    for start in range(0, len(offset), block):
        sl = slice(start, start + block)
        present = np.isfinite(offset[sl]) & np.isfinite(design[sl]).all(axis=1)
        if exposure is not None:
            present &= np.isfinite(exposure[sl])
        valid = np.flatnonzero(present)
        if not valid.size:
            continue
        x, o = design[sl][valid], offset[sl][valid]
        present_exposure = None if exposure is None else exposure[sl][valid]
        scale, shift = (1., 0) if present_exposure is None else np.frexp(present_exposure)
        with np.errstate(all="ignore"):
            rough = o + x @ parts[0]
            k = np.clip(np.rint(rough / _LOG2_HI), -1075 - shift, 1024 - shift)
            rows = np.column_stack((*(x for _ in parts), o, k, k))
            answer = _accurate_matmul(rows, coefficients)
            if answer is None:
                reduced = np.zeros_like(o)
                reliable = np.zeros(len(o), dtype=bool)
            else:
                v, bound = answer
                reduced = v[:, 0]
                radius = bound[:, 0]
                if point is not None and point.tail_bound:
                    radius = radius + point.error_bound(x)
                reliable = np.isfinite(reduced) & (radius <= np.finfo(float).eps / 4)
            if present_exposure is None:
                mantissa = np.exp(reduced)
                # The first-order exponential at these midpoints can round to
                # the wrong side. Resolve them using the unrounded index.
                eps = np.finfo(float).eps
                midpoint = np.where(reduced > 0., eps / 2, -eps / 4)
                reliable &= np.abs(reduced - midpoint) > 2 * eps**2
            else:
                mantissa = scale + scale * np.expm1(reduced)
            exponent = k.astype(np.int64) + shift
            values = np.ldexp(mantissa, exponent)
            limits = np.finfo(float)
            reliable &= np.isfinite(values) & (values < np.nextafter(limits.max, 0.0))
            # Subnormal outputs have integer coordinates in units of 2**-1074.
            # A second rounding can cross a midpoint, including the tie at zero.
            sub = reliable & (values <= limits.tiny)
            units = np.ldexp(mantissa[sub], exponent[sub] + 1074)
            distance = np.abs((units - np.floor(units)) - 0.5)
            reliable[sub] = (values[sub] > 0) & (distance > 4 * limits.eps * units)
        for j in np.flatnonzero(~reliable):
            eta = point.index(x[j], o[j]) if point is not None else _affine(x[j], o[j], parts)
            values[j] = _exact_mean(eta, 1. if present_exposure is None else present_exposure[j])
        result[start + valid] = values
    return result
