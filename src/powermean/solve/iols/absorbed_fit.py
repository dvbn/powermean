"""Solve joint fixed-family models on an absorbed sample."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, NamedTuple, TypeVar

import numpy as np
import pandas as pd

from powermean import fit as package_fit
from powermean.fe.reductions import immutable_array
from powermean.interface.cancelled_selection import default_diagnostic
from powermean.interface.fe_dispatch import _note_unconfirmed
from powermean.interface.fe_root import coverage_warning
from powermean.interface.options import (
    preparation_of,
    resolve_omega,
    resolve_start,
    resolve_variance,
)
from powermean.interface.preparation import prepare_problem
from powermean.interface.sample import (
    _prepare_owned_sample,
    analysis_record,
    light_screens,
)
from powermean.interface.sample_records import SampleRequest, same_grouping
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.results.saturated import NOTE as SATURATED_NOTE
from powermean.results.saturated import saturated_covariance
from powermean.solve.iols.absorbed_equation import Equation, Point
from powermean.solve.iols.absorbed_projection import EffectSpace, ModelSpace, RankFactor
from powermean.solve.iols.absorbed_terminal import (
    IndexCorrectionError,
    SlopeInference,
    confirm_overlap,
    endpoint,
    endpoint_rows,
    inference_saturated,
    slope_covariance,
)
from powermean.solve.iols.absorbed_ppml import solve_ppml
from powermean.solve.iols.options import DELTA_GRID, IolsOptions
from powermean.solve.newton_check import index_check
from powermean.solve.options import SolverOptions
from powermean.solve.support_problem import NONE
from powermean.solve.warm_joint_native import NativeProjection


class _SampleDisposition(NamedTuple):
    """Presolve provenance retained after releasing the full sample outcome."""

    analysis: str
    unconfirmed_positions: IndexArray


_T = TypeVar("_T")


class SolvedPoint(NamedTuple, Generic[_T]):
    """Native endpoint and original-equation evidence before covariance contraction."""

    point: Point
    endpoint: _T
    evaluations: int
    eps: float
    seconds: dict[str, float]
    profiled: bool


@dataclass(frozen=True)
class PreparedGeometry:
    """One invocation's optional rank projection and fitting geometry controls."""

    allow_fast: bool
    factor_fe: bool
    sparse_score: bool
    component_factors: bool
    rank: RankFactor | None

    @classmethod
    def for_fit(cls, omega, family, *, sample_analysis, start, options, factor_fe, weighted):
        """Keep R316's admission for each exact projection and rank handoff."""
        ppml = family == PowerVariance(1) or family == NB2Variance(0)
        shared_metric = isinstance(family, NB2Variance) or (
            isinstance(family, PowerVariance) and 1 <= family.tau <= 2
        )
        no_custom_start = options is None and start is None
        allow_fast = (omega != 0 and ppml) or (no_custom_start and shared_metric)
        sparse_score = omega != 0 and ppml and no_custom_start
        rank = (
            RankFactor(sparse_score=sparse_score)
            if (
                allow_fast and factor_fe and omega != 0 and shared_metric
                and sample_analysis == "light" and not weighted
            )
            else None
        )
        return cls(allow_fast, factor_fe, sparse_score, ppml, rank)

    def model_space(self, outcome) -> ModelSpace:
        """Use the rank projection only if its grouping survived the sample walk."""
        sample = outcome.sample
        rank = self.rank
        if rank is not None and (
            rank.grouping is not sample.grouping or sample.data.weights is not None
        ):
            rank = None
        views = (
            _rank_within(
                sample, outcome.collinearity.analysis,
                checked_rank=rank is not None and rank.accepted,
            )
            if self.allow_fast and outcome.collinearity is not None
            else None
        )
        return _space(
            sample, views, allow_fast=self.allow_fast, factor_fe=self.factor_fe, rank=rank,
            component_factors=self.component_factors, sparse_score=self.sparse_score,
        )


@dataclass(frozen=True, eq=False)
class AbsorbedIolsFit:
    """Slopes, ordinary robust covariance and the accepted in-sample index."""

    coefficients: FloatArray
    covariance: FloatArray | None
    terms: tuple[str, ...]
    positions: np.ndarray
    fe_index: FloatArray
    log_power_mean: FloatArray
    newton_rms: float
    evaluations: int
    score: float
    level_score: float
    feasibility: float
    seconds: dict[str, float]
    sample_analysis: str
    unconfirmed_positions: IndexArray
    covariance_note: str | None
    standard_errors: FloatArray
    covariance_error: str | None
    fe_fallbacks: tuple[str, ...] = ()

    def predict(self) -> FloatArray:
        """Fitted conditional power mean, in the retained input order."""
        with np.errstate(over="raise"):
            return np.exp(self.log_power_mean)


def fit_absorbed_iols(
    formula: str,
    data: pd.DataFrame,
    *,
    omega=1.0,
    tau=None,
    variance=None,
    start=None,
    bread="observed",
    options=None,
    fe_projection="factor",
    **sample_options,
):
    """Private formula-to-result fit with ordinary robust Stata-preset inference.

    Accept the frozen light or exact sample walk. Unweighted log-OLS delegates
    to the package linear fit. Weighted log-OLS and nonlinear fits return the
    compact accepted point. A caller start contains reported active slopes.
    The private default keeps exact group projections and offers the bounded
    reduced FE factor on irregular layouts. "grouped" selects the comparison path.
    """
    if fe_projection not in {"grouped", "factor"}:
        raise ValueError("fe_projection must be grouped or factor")
    before = perf_counter()
    omega = resolve_omega(omega)
    family = resolve_variance(tau, variance, omega=omega)
    sample_analysis = sample_options.pop("sample_analysis", "light")
    if sample_analysis not in {"light", "exact"} or bread not in {
        "expected",
        "observed",
    }:
        raise ValueError("unknown sample analysis or covariance bread")
    allowed = {
        "positive_only",
        "subset",
        "weights",
        "weight_type",
        "offset",
        "exposure",
    }
    if unknown := sample_options.keys() - allowed:
        raise TypeError(f"unknown sample options: {sorted(unknown)}")
    keywords = {**sample_options, "vcov": "robust"}
    if omega == 0 and sample_options.get("weights") is None:
        return package_fit(
            formula,
            data,
            omega=0,
            variance=family,
            bread=bread,
            start=start,
            sample_analysis=sample_analysis,
            **keywords,
        )
    geometry = PreparedGeometry.for_fit(
        omega, family, sample_analysis=sample_analysis, start=start, options=options,
        factor_fe=fe_projection == "factor", weighted=keywords.get("weights") is not None,
    )
    prepared, disposition = _sample(
        formula,
        data,
        keywords,
        omega,
        family,
        sample_analysis=sample_analysis,
        allow_fast=geometry.allow_fast,
        factor_fe=geometry.factor_fe,
        sparse_score=geometry.sparse_score,
        _geometry=geometry,
    )
    _note_unconfirmed(disposition.unconfirmed_positions.size, stacklevel=3)
    if omega == 0:
        sample, _, space = prepared
        supplied = resolve_start(start)
        if supplied is not None and supplied.shape != (space.k,):
            raise ValueError("start needs one finite reported slope per active term")
        return _weighted_linear(sample, space, before, disposition, bread)
    return _nonlinear(
        prepared,
        family,
        start=start,
        bread=bread,
        options=options,
        sample_analysis=sample_analysis,
        before=before,
        disposition=disposition,
    )


def _sample(
    formula, data, keywords, omega, family, *, sample_analysis, allow_fast, factor_fe,
    sparse_score=False, _geometry=None,
):
    prep = prepare_problem(
        formula,
        data,
        preparation_of(keywords, has_fixed_effects=True),
        _single_fit=True,
    )
    if not prep.has_fixed_effects:
        raise ValueError("the absorbed candidate needs an additive FE formula")
    request = SampleRequest.default(
        omega,
        None if omega == 0 else family,
        keywords.get("positive_only", False),
        default_diagnostic(),
    )
    frame = prep.retained_preparation._for_fit().context.new_fit_frame()
    shared_metric = isinstance(family, NB2Variance) or (
        isinstance(family, PowerVariance) and 1 <= family.tau <= 2
    )
    if _geometry is None:
        rank = (
            RankFactor(sparse_score=sparse_score)
            if (
                allow_fast and factor_fe and omega != 0 and shared_metric
                and sample_analysis == "light" and keywords.get("weights") is None
            )
            else None
        )
        _geometry = PreparedGeometry(
            allow_fast, factor_fe, sparse_score,
            family == PowerVariance(1) or family == NB2Variance(0), rank,
        )
    outcome = _prepare_owned_sample(
        frame,
        request,
        retain_start_data=True,
        light_screens=sample_analysis == "light",
        defer_existence=sample_analysis == "light",
        rank_projection=_geometry.rank,
        reuse_flagged_support_design=(omega == 1 and family == PowerVariance(1)),
    )
    if outcome.sample is None:
        raise ArithmeticError(f"joint FE sample refused: {outcome.status}")
    sample = outcome.sample
    # R85 ends its walk after one unconfirmed removal and a final closure.
    unconfirmed = next(
        (
            s.unconfirmed_positions
            for s in light_screens(outcome) or ()
            if s.unconfirmed_positions is not None
        ),
        NONE,
    )
    disposition = _SampleDisposition(
        analysis_record(sample_analysis, outcome), unconfirmed
    )
    return (
        (sample, request, _geometry.model_space(outcome)),
        disposition,
    )


def _rank_within(sample, analysis, *, checked_rank=False):
    """Offer checked unit-metric residuals only on the same rows, effects and slopes."""
    if (
        analysis is None
        or len(sample.grouping.blocks) < 3
        or sample.design is None
        or sample.data.weights is not None
        or analysis.fresh is None
    ):
        return None
    result = analysis.absorption
    if result is None or result.status != "converged":
        return None
    if checked_rank:
        # The owned sample holds the exact admitted final grouping and its rows.
        if result.state.grouping is not sample.grouping:
            return None
    elif (
        not np.array_equal(analysis.positions, sample.positions)
        or not same_grouping(result.state.grouping, sample.grouping)
    ):
        return None
    column_index = {name: i for i, name in enumerate(result.state.columns)}
    cached = []
    for j, original in enumerate(sample.active):
        k = column_index.get(sample.active_names[j])
        if k is None:
            cached.append(None)
        else:
            cached.append(
                (
                    result.residual[:, k],
                    analysis.columns[original].scale / sample.design.scale[j],
                    analysis.fresh.column_errors[k],
                )
            )
    return cached


def _space(
    sample, views, *, allow_fast, factor_fe, rank, component_factors=False,
    sparse_score=False,
):
    x = (
        np.empty((len(sample.positions), 0))
        if sample.design is None
        else sample.design.matrix
    )
    effects = rank.effects if rank is not None else None
    if effects is None:
        effects = EffectSpace(
            tuple(block.codes for block in sample.grouping.blocks),
            sample.data.weight_values,
            allow_fast=allow_fast,
            factor_fe=factor_fe,
            sparse_score=sparse_score,
            native_projection=(
                None if factor_fe else NativeProjection(sample.grouping, sample.active_names)
            ),
        )
    if component_factors:
        effects.admit_component_factors()
    return ModelSpace(
        x,
        effects,
        rank_within=views,
        checked_rank=rank is not None and rank.accepted,
        weighted_linear=sample.omega == 0,
    )


def _reported_covariance(inference, space, bread):
    """Return robust covariance or report its saturation at the accepted point."""
    if inference is not None:
        return inference
    if not space.k:
        return SlopeInference(immutable_array(np.empty((0, 0))), immutable_array([]))
    record = saturated_covariance(
        "robust", None, bread, len(space.x), space.k, stacklevel=4
    )
    return SlopeInference(
        record.reported_covariance, record.standard_errors, note=SATURATED_NOTE
    )


def _weighted_linear(sample, space, before, disposition, bread):
    """Direct weighted FWL on log outcomes; retain slope inference and the FE index."""
    weight = space.effects.weight
    prepared = perf_counter()
    rhs = sample.problem.response - sample.problem.offset
    state = space.project(rhs)
    fitted = space.lift(state)
    residual = rhs - fitted
    theta = state[: space.k]
    fe = fitted - space.x @ theta
    controls = SolverOptions()
    score = weight * residual
    slope = float(np.max(np.abs(space.x.T @ score), initial=0)) / weight.sum()
    levels = max(
        np.max(np.abs(np.bincount(g, score) / mass))
        for g, mass in zip(space.effects.groups, space.effects.mass, strict=True)
    )
    feasibility = np.max(np.abs(space.effects.project(fe) - fe))
    correction = space.lift(space.project(residual))
    check = index_check(
        correction,
        weight if sample.data.weights.frequency else np.ones_like(weight),
        controls.tol,
    )
    if not (
        check.passed
        and slope <= controls.gradient_tol
        and levels <= controls.tol
        and feasibility <= controls.tol
    ):
        raise ArithmeticError("weighted log-OLS failed its original-equation checks")
    solved = perf_counter()
    covariance = None
    if not inference_saturated(sample, space):
        influence = space.slope_map.T * residual[:, None]
        covariance = slope_covariance(sample, influence)
    inference = _reported_covariance(covariance, space, bread)
    beta = sample.order_scale.coefficients(theta) if space.k else theta
    return AbsorbedIolsFit(
        immutable_array(beta),
        inference.covariance,
        tuple(sample.active_names),
        sample.positions,
        immutable_array(fe),
        immutable_array(fitted + sample.problem.offset),
        check.residual,
        0,
        slope,
        float(levels),
        float(feasibility),
        {
            "prepare": prepared - before,
            "initializer": 0.0,
            "solve": solved - prepared,
            "support": 0.0,
            "inference": perf_counter() - solved,
        },
        sample_analysis=disposition.analysis,
        unconfirmed_positions=disposition.unconfirmed_positions,
        covariance_note=inference.note,
        standard_errors=inference.standard_errors,
        covariance_error=inference.covariance_error,
        fe_fallbacks=tuple(space.effects.fallbacks),
    )


def _initialize(prepared, family, start, options, controls, *, automatic, basis=None):
    sample, request, space = prepared
    z, omega, x = sample.problem.response, sample.omega, space.x
    outside = isinstance(family, PowerVariance) and not 1 <= family.tau <= 2
    ppml = family == PowerVariance(1) or family == NB2Variance(0)
    equation = Equation(
        space,
        z,
        sample.problem.offset,
        family,
        profile=not outside and start is None,
        quotient=(automatic or (ppml and start is None)) and not outside,
    )
    initial = None
    evaluations = 0
    if outside and basis is None:
        coverage_warning(sample, family, stacklevel=2, certification="convergence")
    if start is not None:
        initial = space.project(x @ start)
    elif outside:
        convex = Equation(
            space, z, sample.problem.offset, PowerVariance(1 if family.tau < 1 else 2)
        )
        pilot = convex.solve(options, controls)
        if family.tau < 1 and np.any(z == 0):
            pilot_request = SampleRequest.default(
                omega, convex.variance, request.positive_only, default_diagnostic()
            )
            confirm_overlap(
                sample, convex.variance, space, pilot, pilot_request.support
            )
        if basis is None:
            endpoint(sample, space, pilot, None, controls.tol)
        else:
            endpoint_rows(sample, space, pilot, None, controls.tol, basis=basis)
        initial = space.project(pilot.index - sample.problem.offset)
        evaluations = convex.evaluations
    grouped_open = (
        start is None and options.delta_grid == DELTA_GRID
        if ppml else automatic and not outside and (equation.tau != 2 or np.all(z > 0))
    )
    return equation, initial, evaluations, grouped_open


def _nonlinear(
    prepared_sample,
    family,
    *,
    start,
    bread,
    options,
    sample_analysis,
    before,
    disposition,
):
    sample, _, space = prepared_sample
    if start is not None:
        start = resolve_start(start)
        if start.shape != (space.k,) or not np.isfinite(start).all():
            raise ValueError("start needs one finite reported slope per active term")
        if space.k:
            start = sample.order_scale.solver_coefficients(start)
    controls = SolverOptions()
    solved = solve_prepared(
        prepared_sample,
        family,
        start=start,
        options=options,
        controls=controls,
        sample_analysis=sample_analysis,
        before=before,
        finish=lambda point: endpoint(sample, space, point, bread, controls.tol),
    )
    point = solved.point
    cov, newton_rms = solved.endpoint
    inference = _reported_covariance(cov, space, bread)
    theta = point.state[: space.k] / space.sd
    index = point.index / sample.omega
    fe_index = (point.index - sample.problem.offset - space.x @ theta) / sample.omega
    beta = sample.design.order_scale(sample.omega).coefficients(theta) if space.k else theta
    return AbsorbedIolsFit(
        immutable_array(beta),
        inference.covariance,
        tuple(sample.active_names),
        sample.positions,
        immutable_array(fe_index),
        immutable_array(index),
        newton_rms,
        solved.evaluations,
        point.slope_score,
        point.level_score,
        point.feasibility,
        solved.seconds,
        sample_analysis=disposition.analysis,
        unconfirmed_positions=disposition.unconfirmed_positions,
        covariance_note=inference.note,
        standard_errors=inference.standard_errors,
        covariance_error=inference.covariance_error,
        fe_fallbacks=tuple(space.effects.fallbacks),
    )


def solve_prepared(
    prepared_sample,
    family,
    *,
    start,
    options,
    controls,
    sample_analysis,
    before,
    finish: Callable[[Point], _T],
    basis=None,
) -> SolvedPoint[_T]:
    """Finish once at the native checked endpoint. Start uses solver coordinates."""
    sample, request, space = prepared_sample
    omega = sample.omega
    z = sample.problem.response
    automatic = options is None and start is None
    if options is None:
        options = IolsOptions(iols_backend="numpy")
    if not isinstance(options, IolsOptions):
        raise TypeError("options must be an IolsOptions record")
    if options.backend_explicit and options.iols_backend != "numpy":
        raise ValueError("the separate absorbed IOLS candidate uses the NumPy backend")
    prepared = perf_counter()
    equation, initial, evaluations, grouped_open = _initialize(
        prepared_sample, family, start, options, controls, automatic=automatic, basis=basis
    )
    initialized = perf_counter()
    terminal = None
    support_seconds = inference_seconds = 0.0

    def certify(point):
        nonlocal support_seconds, inference_seconds
        mark = perf_counter()
        space.effects.release_sparse_score()
        # Original-outcome PPML uses the shared sample and convergence checks.
        # Explicit exact sample analysis runs in the shared preparation above.
        if (
            not (omega == 1 and equation.tau == 1)
            and request.support is not None
            and sample_analysis == "light"
            and np.any(z == 0)
        ):
            confirm_overlap(
                sample, family, space, point, request.support,
                _reuse_rectifier_design=family == PowerVariance(1),
            )
        now = perf_counter()
        support_seconds += now - mark
        try:
            return finish(point)
        finally:
            inference_seconds += perf_counter() - now

    def admit_opening(point):
        nonlocal terminal
        try:
            terminal = certify(point)
        except IndexCorrectionError:
            return False
        return True

    if equation.tau == 1:
        point = solve_ppml(
            equation, options, controls, initial,
            grouped_open=grouped_open, certify=admit_opening, conjugate=automatic,
        )
    else:
        point = equation.solve(
            options, controls, initial,
            grouped_open=grouped_open, admit_opening=admit_opening,
        )
    iterated = perf_counter()
    time_in_solve = support_seconds + inference_seconds
    if terminal is None:
        terminal = certify(point)
    return SolvedPoint(
        point,
        terminal,
        evaluations + equation.evaluations,
        options.eps,
        {
            "prepare": prepared - before,
            "initializer": initialized - prepared + equation.pilot_seconds,
            "solve": iterated - initialized - equation.pilot_seconds - time_in_solve,
            "support": support_seconds,
            "inference": inference_seconds,
        },
        equation.profile,
    )
