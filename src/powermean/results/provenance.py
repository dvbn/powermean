"""The provenance of a result: what actually ran, recorded beside the estimates.

``design/02_computation.md``, Section 9 ("each result records: package version;
hashes of the compiled kernels and of the carried scikit-learn files, and the provider
used; the resolved estimator, solver, options and start; the trace summary
(iterations, line-search trials, retries, absorption sweeps, wall time by stage); and
a fingerprint of the estimation sample"); ``design/11_engineering.md``, Section 3.1,
rule 4 ("the result records which implementation ran"), Section 5, rules 7 and 10;
``design/01_statistical_core.md``, Sections 6 and 7; decisions D24, D40, D50, D55 and
D58.

The record is formed once from the retained state and reports, as values that JSON
holds, each nested value owned and read-only (a mapping as a read-only view, a list or
a tuple as a tuple, recursively, so that no nested value is a mutable escape hatch
into the record), and ``to_dict`` returns a fresh plain copy of every record on every
call (dicts and lists, recursively, with the meaning that JSON gives them), so that
an edit of a copy reaches nothing retained:

- the versions of the package, of Python, of the platform, of NumPy and pandas as
  imported, and of the installed SciPy, Formulaic and within-py distributions
  (within-py starts the absorptions of fixed-effect log-OLS, ruling 79);
- the implementation of the row operations and of the iteration: NumPy throughout,
  no compiled kernel at the first milestone; the Newton provider and its version; the
  SHA-256 of the carried scikit-learn files that ran (the Newton iteration of the
  bundled provider, the linear loss of both providers, decision D50), read from the
  installed files, which is a record of what ran and no claim of parity with any
  other implementation or of a whole-fit comparison with a source;
- the solver, the resolved settings as stored, the start with its origin, and the
  trace of the solve: the attempts with their native reasons, iterations, line
  searches, trials, evaluations, warnings and timing, the retained attempt, the
  assessments of the retry, and whether a retry made no measurable progress; for a
  joint root solve outside ``[1, 2]``, the initializer (the caller's start, or the
  nearest convex fit with its own trace, status and certificate summary), the merit
  metric, the root-Newton options, every stage with its attempts and certificate
  summary, the target stage, the continuation, the counts and the counted work; the
  start that the caller requested on the reported scale, where one was given, beside
  the solver's start in its own coordinates (task M0.22: both coordinate meanings);
  on the linear route the least-squares driver, its cutoff, rank and singular values,
  and the requested start mapped to the coordinates of the solver by the accepted
  forward map at the order zero, recorded as not used, since the least-squares solve
  reads no start and has no iterative trace;
  for a supplied point without a solve, no trace; for an automatic start with a
  nonfinite
  intercept or an IOLS scale-floor refusal, the failure record and no trace;
- the status of the solve by the accepted rules, the level of the certificate,
  whether the point is certified, whether its inference is degenerate (D49), the
  coverage label of the theory and its basis (file 01, Section 6; D58);
- the estimator record, the kind of the weights and the columns that the preparation
  read, an offset or exposure expression being recorded as the text it was given;
  the formula's first part, its terms and the columns of the data that they read,
  the Formulaic version and the names of the coefficients;
- the fingerprint of the sample and its accounting: input rows, retained rows, the
  statistical count, the counts by reason and by variable group, the conditioning on
  positive outcomes and the rows whose subset condition was missing;
- the convention of the default covariance: method, cluster, bread, coordinate,
  factor, counts, rank and diagnostics; on fixed-effect log-OLS, ``rank`` is the
  exact rank of the design where the request forms it (HC2 to HC5, or
  ``absorbed_count="exact"``) and ``None`` otherwise, and ``K`` the parameter count
  that the factor or the reference reads, on a request that reads one (ruling 80);
- the references retained with the result (:mod:`powermean.results.citations`).
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import platform
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from powermean.data.retained import OrderSample
from powermean.model.variance import PowerVariance
from powermean.results import citations, naming
from powermean.results.retained import AnyCandidate, RetainedFit
from powermean.results.retained_gamma import RetainedGammaResult
from powermean.results.sample import SampleView
from powermean.solve.cancelled_records import RootAttemptRecord
from powermean.solve.iols.candidate import IolsCandidate
from powermean.solve.iols.normalization import IolsScaleFailure
from powermean.solve.joint_root import summary_of
from powermean.solve.joint_root_records import (
    JointRootCandidate,
    JointRootInitializer,
    StageSummary,
)
from powermean.solve.newton_trace import NewtonAttempt, NewtonCandidate
from powermean.solve.starts import Start

# The carried scikit-learn files (PROVENANCE.md, Section 6), by the provider that
# runs them: the Newton iteration of the bundled provider, the linear loss of both
# (decision D50).  Read as files by path, so that this module imports no vendor code
# (rule 4 of file 11, Section 3.1): the folder beside this package's result layer,
# located from this module and not through the root package, which a lower layer
# does not import (the root names the public API for the type checker, and the
# import graph of the contracts reads that name).
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VENDOR = PACKAGE_ROOT / "_vendor"
NATIVE_IOLS = PACKAGE_ROOT / "_native" / "iols"
SOLVE_IOLS = PACKAGE_ROOT / "solve" / "iols"
NEWTON_FILE = "vendor_newton.py"
LINEAR_LOSS_FILE = "vendor_linear_loss.py"
IOLS_BIND_CPP_FILE = "bind.cpp"
IOLS_KERNEL_PY_FILE = "kernel.py"
IMPLEMENTATION = "NumPy row operations and iteration; no compiled kernel"
IOLS_CPP_IMPLEMENTATION = (
    "NumPy row operations; compiled pybind11/Eigen IOLS direct fixed-tau kernel"
)
IOLS_NUMPY_IMPLEMENTATION = (
    "NumPy row operations and NumPy reference IOLS direct fixed-tau kernel"
)
Record = Mapping[str, object]


def _frozen_value(value: object) -> object:
    """A read-only form of a value: mappings to read-only views, sequences to tuples.

    Recursive, so that a list inside a mapping inside a tuple is a tuple as well;
    strings, numbers, Booleans and ``None`` are themselves.
    """
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _frozen_value(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(_frozen_value(item) for item in value)
    return value


def _frozen(mapping: Mapping[str, object]) -> Record:
    """A read-only view of a mapping, every nested value frozen as well."""
    return MappingProxyType(
        {key: _frozen_value(value) for key, value in mapping.items()}
    )


def _thawed(value: object) -> object:
    """A fresh plain copy of a frozen value: mappings to dicts, tuples to lists.

    Recursive; the copy shares no container with the record, so that an edit of it
    reaches nothing retained.
    """
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thawed(item) for item in value]
    return value


def file_digest(name: str) -> str:
    """The SHA-256 of a carried file of ``powermean._vendor``, as installed."""
    return hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()


@functools.cache
def _installed(name: str) -> str:
    """The installed distribution's version, read once per process (LEANLOG2).

    Each read of the distribution metadata costs about a millisecond; the version of a
    library imported by this process cannot change within it.  A failed read is not
    remembered.
    """
    return importlib.metadata.version(name)


@functools.cache
def _powermean_version() -> str | None:
    """Use this checkout's project version or the installed distribution's version."""
    if PACKAGE_ROOT.parent.name == "src":
        project_file = PACKAGE_ROOT.parent.parent / "pyproject.toml"
        try:
            with project_file.open("rb") as source:
                project = tomllib.load(source).get("project", {})
        except (OSError, tomllib.TOMLDecodeError):
            return None
        version = project.get("version")
        if project.get("name") == "powermean" and isinstance(version, str):
            return version
        return None
    try:
        return _installed("powermean")
    except importlib.metadata.PackageNotFoundError:
        return None


def versions() -> Record:
    """The versions of the package and of the libraries, as imported."""
    return _frozen(
        {
            "powermean": _powermean_version(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": _installed("scipy"),
            "formulaic": _installed("formulaic"),
            "within-py": _installed("within-py"),
        }
    )


def _attempt(attempt: NewtonAttempt, coordinates: str) -> Record:
    """The trace of one attempt."""
    assessment = attempt.assessment
    precise = attempt.state.represented_point
    return _frozen(
        {
            "reason": attempt.reason,
            **({"native_half_decrement": attempt.native_half_decrement} if attempt.native_half_decrement is not None else {}),
            "message": attempt.message,
            "iterations": attempt.iterations,
            "line_searches": attempt.line_searches,
            "trials": attempt.trials,
            "refused_trials": attempt.refused_trials,
            "evaluations": {
                "loss": attempt.evaluations.loss,
                "loss_gradient": attempt.evaluations.loss_gradient,
                "gradient_hessian": attempt.evaluations.gradient_hessian,
                "gradient": attempt.evaluations.gradient,
            },
            "warnings": tuple(attempt.warnings),
            "wall": attempt.timing.wall,
            "cpu": attempt.timing.cpu,
            **({} if precise is None else {
                "coordinates": coordinates, "exact_response": precise.origin is not None,
            }),
            "assessment": None
            if assessment is None
            else {
                "accepted": assessment.accepted,
                "score": assessment.score,
                "error": assessment.error,
            },
        }
    )


def _start(start: Start) -> dict[str, object]:
    """A start in the coordinates of the solver, with its origin."""
    return {
        "coefficients": tuple(start.coefficients.tolist()),
        "source": start.source,
        "intercept": start.intercept,
        "mean": start.mean,
        "coordinates": "solver",
    }


def _newton(candidate: NewtonCandidate, *, poisson: bool = False) -> dict[str, object]:
    """The trace of a convex Newton solve, as plain values."""
    coordinates = "compensated Poisson" if poisson else "compensated"
    return {
        "provider": candidate.provider,
        "provider_version": candidate.provider_version,
        "start": _start(candidate.start),
        "attempts": tuple(_attempt(attempt, coordinates) for attempt in candidate.attempts),
        "retained": candidate.retained,
        "retries": len(candidate.attempts) - 1,
        "iterations": candidate.iterations,
        "evaluations": candidate.evaluations.total,
        "fallback_triggers": candidate.fallback_triggers,
        "no_measurable_progress": candidate.no_measurable_progress,
        "assessments": candidate.assessments,
        "assessment_wall": candidate.assessment_timing.wall,
        "assessment_cpu": candidate.assessment_timing.cpu,
        "wall": candidate.timing.wall,
        "cpu": candidate.timing.cpu,
    }


def _summary(summary: StageSummary) -> dict[str, object]:
    """The gates and quantities of a certificate summary, as plain values."""
    return {
        "level": summary.level,
        "strict": tuple(summary.strict),
        "secondary": tuple(summary.secondary),
        "scaled_score": summary.scaled_score,
        "index_correction": summary.index_correction,
        "rcond": summary.rcond,
        "positive_definite": summary.positive_definite,
        "conditioned": summary.conditioned,
        "score_metric": summary.score_metric,
        "errors": dict(summary.errors),
    }


def _root_attempt(attempt: RootAttemptRecord) -> dict[str, object]:
    """One root-Newton attempt: its native reason, counts and merit values."""
    return {
        "reason": attempt.native,
        "message": attempt.message,
        "iterations": attempt.iterations,
        "evaluations": attempt.evaluations,
        "backtracks": attempt.backtracks,
        "initial_merit": attempt.initial_merit,
        "final_merit": attempt.final_merit,
    }


def _initializer(initializer: JointRootInitializer) -> dict[str, object]:
    """The start of a root solve: the caller's, or the nearest convex fit's record."""
    newton, certificate = initializer.newton, initializer.certificate
    return {
        "kind": initializer.kind,
        "tau": None if initializer.variance is None else initializer.variance.tau,
        "certified": initializer.certified,
        "converged": initializer.converged,
        "native_opening": False if newton is None else newton.native_opening,
        "status": initializer.status,
        "reason": initializer.reason,
        "point": tuple(initializer.point.tolist()),
        "coordinates": "solver",
        "certificate": None
        if certificate is None
        else _summary(summary_of(certificate)),
        "trace": None if newton is None else _newton(newton),
    }


def _root_trace(candidate: JointRootCandidate) -> Record:
    """The trace of a joint root solve outside ``[1, 2]`` (module docstring)."""
    stages = tuple(
        {
            "tau": stage.variance.tau,
            "attempts": tuple(_root_attempt(attempt) for attempt in stage.attempts),
            "retained": stage.retained,
            "status": stage.status,
            "iterations": stage.iterations,
            "evaluations": stage.evaluations,
            "certificate": _summary(stage.summary) if stage.summary is not None else None,
            **({"convergence": asdict(stage.convergence)} if stage.convergence is not None else {}),
        }
        for stage in candidate.stages
    )
    work = {
        count.name: {"begun": count.begun, "completed": count.completed}
        for count in candidate.work.counts
    }
    return _frozen(
        {
            "route": "joint root Newton outside tau in [1, 2]",
            "start": _start(candidate.start),
            "initializer": _initializer(candidate.initializer),
            "merit_metric": candidate.merit_metric,
            "merit_formed": candidate.merit_cholesky is not None,
            "root_options": dict(candidate.root_options.to_dict()),
            "stages": stages,
            "target_stage": candidate.target_stage,
            "continuation_used": candidate.continuation_used,
            "reason": candidate.reason,
            "iterations": candidate.iterations,
            "evaluations": candidate.evaluations,
            "root_iterations": candidate.root_iterations,
            "root_evaluations": candidate.root_evaluations,
            "work": work,
            "wall": candidate.timing.wall,
            "cpu": candidate.timing.cpu,
        }
    )


def trace(candidate: AnyCandidate, *, poisson: bool = False) -> Record:
    """The trace of a solve: provider, start, attempts, retry, counts and timing."""
    if isinstance(candidate, JointRootCandidate):
        return _root_trace(candidate)
    if isinstance(candidate, IolsCandidate):
        return _frozen(
            {
                "requested_backend": candidate.requested_backend,
                "preferred_backend": candidate.preferred_backend,
                "actual_backend": candidate.actual_backend,
                "backend_explicit": candidate.iols_options.backend_explicit,
                "fallback_used": candidate.fallback_used,
                "availability_reason": candidate.availability_reason,
                "reason": candidate.reason,
                "start_policy": "kernel_internal_log1p_ols_on_demeaned_x",
                "iterations": candidate.iterations,
                "phase1_evaluations": candidate.phase1_iterations,
                "phase2_evaluations": candidate.phase2_iterations,
                "rho_restarts": candidate.rho_restarts,
                "iteration": candidate.direct_result.iteration,
                "diagnostics": candidate.direct_result.diagnostics,
                "backend_details": candidate.direct_result.backend_details,
                "adapter_diagnostics": candidate.diagnostics,
                "native_status": candidate.adapter_result.native_status,
                "failure_reason": candidate.adapter_result.failure_reason,
                "omega": candidate.omega,
                "column_scale": tuple(candidate.design_scale.tolist()),
                "intercept_column": candidate.intercept,
                "wall": candidate.timing.wall,
                "cpu": candidate.timing.cpu,
            }
        )
    return _frozen(_newton(candidate, poisson=poisson))


def carried_files(candidate: AnyCandidate | None) -> Record:
    """The digests of the carried files that ran: none on the linear route.

    A joint root solve runs no carried file itself; its nearest convex initializer
    ran the convex Newton iteration, whose files are recorded, and a caller's start
    ran none.
    """
    if candidate is None:
        return _frozen({})
    if isinstance(candidate, JointRootCandidate):
        return carried_files(candidate.initializer.newton)
    if isinstance(candidate, IolsCandidate):
        sources = candidate.direct_result.backend_details["source_files"]
        return _frozen({name: metadata["sha256"] for name, metadata in sources.items()})
    files = {LINEAR_LOSS_FILE: file_digest(LINEAR_LOSS_FILE)}
    if candidate.provider == "bundled":
        files[NEWTON_FILE] = file_digest(NEWTON_FILE)
    return _frozen(files)


def _linear_start(retained: RetainedFit) -> dict[str, object] | None:
    """The requested start in the coordinates of the solver, on the linear route.

    The accepted forward map of the order scale at the order zero, ``theta_j = d_j
    beta_j``, of the start that the caller gave; the least-squares solve read no
    start, which ``used`` says, and no trace exists for it.
    """
    start = retained.requested_start
    if start is None:
        return None
    mapped = retained.sample.order_scale.solver_coefficients(start)
    return {
        "coefficients": tuple(mapped.tolist()),
        "source": "user",
        "coordinates": "solver",
        "used": False,
    }


def _linear(retained: RetainedFit) -> Record | None:
    """The least-squares solve of the linear route, as the candidate reports it."""
    linear = retained.linear
    if linear is None:
        return None
    factorization = linear.factorization
    displacement = {}
    if retained.linear_chart is not None:
        chart, initial = retained.linear_chart, retained.linear_origin
        remainder = None if retained.theta is None else chart.reported(retained.theta)[1].tolist()
        displacement = {
            "coordinates": "scaled displacement from the anchor",
            "exact_row_identities": chart.origin_scope == "equation",
            "affine_origin": chart.origin_scope,
            "anchor": chart.anchor.tolist(),
            "displacement": None if retained.theta is None else retained.theta.tolist(),
            "reported_remainder": remainder,
        }
        if initial is not None:
            displacement.update(
                initial_scaled_coefficients=initial.gamma,
                initial_strict=initial.strict,
                initial_secondary=initial.secondary,
                initial_reported_corrections=initial.corrections,
                initial_reported_standard_errors=initial.standard_errors,
            )
    return _frozen(
        {
            **displacement,
            "reason": linear.reason,
            "message": linear.message,
            "driver": None if factorization is None else factorization.driver,
            "cutoff": None if factorization is None else factorization.cutoff,
            "rank": None if factorization is None else factorization.rank,
            "singular_values": None
            if factorization is None
            else tuple(factorization.singular_values.tolist()),
            "coefficients_formed": linear.coefficients is not None,
            "certified_afresh": retained.certificate is not None,
            "start": _linear_start(retained),
        }
    )


def _requested_start(retained: RetainedFit) -> Record | None:
    """The start given on the reported scale, where the caller gave one."""
    start = retained.requested_start
    if start is None:
        return None
    return _frozen({"coefficients": tuple(start.tolist()), "coordinates": "reported"})


def _failure(retained: RetainedFit) -> Record | None:
    """The measured reason a solve stopped before producing a candidate."""
    failure = retained.failure
    if failure is None:
        diagnostic = retained.sample_failure
        if diagnostic is None:
            return None
        return _frozen(
            {
                "source": "recession"
                if isinstance(diagnostic, RetainedGammaResult)
                else "support",
                "reason": diagnostic.reason,
            }
        )
    if isinstance(failure, IolsScaleFailure):
        return _frozen(
            {
                "source": failure.source,
                "message": failure.message,
                "slope_index": failure.slope_index,
                "slope_name": failure.slope_name,
                "scale": failure.scale,
                "scale_max": failure.scale_max,
                "scale_floor": failure.scale_floor,
                "iterations": failure.iterations,
                "phase1_evaluations": failure.phase1_evaluations,
                "phase2_evaluations": failure.phase2_evaluations,
            }
        )
    return _frozen(
        {
            "source": failure.source,
            "message": failure.message,
            "mean": failure.mean,
            "intercept": failure.intercept,
        }
    )


def _sample(retained: RetainedFit) -> Record:
    """The fingerprint and the accounting of the sample."""
    sample = retained.sample
    view: OrderSample | SampleView = sample
    if retained.exhausted is not None:
        view = SampleView(
            sample,
            retained.labels,
            retained.columns,
            retained.subset_missing,
            exhausted=retained.exhausted,
        )
    ledger = retained.exhausted if retained.exhausted is not None else sample.separation
    totals = None if ledger is None else ledger.totals
    frequency = (
        {}
        if totals is None
        else {
            "frequency_totals": {
                "separated": totals["separated"],
                "retained": totals["retained"],
            }
        }
    )
    return _frozen(
        {
            "fingerprint": view.fingerprint,
            "nobs": sample.nobs,
            "count": view.count,
            "effective_n": view.effective_n,
            "counts": dict(view.counts),
            "missing": dict(sample.missing.counts),
            "subset_missing": retained.subset_missing,
            "positive_only": sample.positive_only,
            "conditioned": sample.conditioned,
            "weight_kind": None
            if sample.data.weights is None
            else sample.data.weights.kind,
            "weights_column": retained.columns.weights,
            "offset_column": retained.columns.offset,
            "exposure_column": retained.columns.exposure,
            "offset_expression": retained.offset_design is not None,
            "cluster_column": retained.columns.cluster,
            "retained_classifications": tuple(sample.metadata),
            **frequency,
        }
    )


def _formula(retained: RetainedFit) -> Record:
    """The fitted right-hand side: terms, columns read, version, coefficient names."""
    design = retained.design
    return _frozen(
        {
            "terms": tuple((term, tuple(columns)) for term, columns in design.terms),
            "variables": tuple(design.variables),
            "formulaic": design.formulaic_version,
            "names": tuple(retained.names),
            "outcome": retained.parts.outcome,
        }
    )


@dataclass(frozen=True, eq=False)
class Provenance:
    """What ran, as read-only records (module docstring).

    ``to_dict`` returns a plain copy that :mod:`json` holds, with ``allow_nan``: the
    timing and the quantities are floats, the trace may hold NaN assessments.
    """

    versions: Record
    implementation: str
    solver: str | None
    carried_files: Record
    options: Record
    trace: Record | None
    linear: Record | None
    status: str | None
    level: str | None
    certified: bool
    degenerate: bool
    coverage: Record
    estimator: Record
    sample: Record
    formula: Record
    covariance: Record | None
    references: tuple[citations.Reference, ...]
    requested_start: Record | None = None
    failure: Record | None = None
    # Owner's ruling R39: how the existence of the estimate was decided when the
    # family's analysis was deferred to the solve (the fit was solved first).
    existence: Record | None = None
    convergence: Record | None = None
    gppml: Record | None = None

    def to_dict(self) -> dict[str, object]:
        """A plain, JSON-compatible copy of every record."""
        return {
            "versions": _thawed(self.versions),
            "implementation": self.implementation,
            "solver": self.solver,
            "carried_files": _thawed(self.carried_files),
            "options": _thawed(self.options),
            "trace": _thawed(self.trace),
            "linear": _thawed(self.linear),
            "status": self.status,
            "level": self.level,
            "certified": self.certified,
            "degenerate": self.degenerate,
            "coverage": _thawed(self.coverage),
            "estimator": _thawed(self.estimator),
            "sample": _thawed(self.sample),
            "formula": _thawed(self.formula),
            "covariance": _thawed(self.covariance),
            "references": [reference.to_dict() for reference in self.references],
            "requested_start": _thawed(self.requested_start),
            "failure": _thawed(self.failure),
            "existence": _thawed(self.existence),
            **({"convergence": _thawed(self.convergence)} if self.convergence is not None else {}),
            **({"gppml": _thawed(self.gppml)} if self.gppml is not None else {}),
        }


def provenance(retained: RetainedFit) -> Provenance:
    """The provenance of a retained fit (module docstring)."""
    candidate, certificate = retained.candidate, retained.certificate
    label = naming.coverage(retained.estimator, certification=retained.certification)
    solver: str | None = None
    implementation = IMPLEMENTATION
    if retained.estimator.route == "linear":
        solver = "linear least squares (scipy.linalg.lstsq)"
    elif candidate is not None:
        solver = retained.computation.solver
        if isinstance(candidate, IolsCandidate):
            implementation = (
                IOLS_CPP_IMPLEMENTATION
                if candidate.actual_backend == "cpp"
                else IOLS_NUMPY_IMPLEMENTATION
            )
    check = retained.convergence
    return Provenance(
        convergence=None if check is None else _frozen({
            **asdict(check), "accepted": check.accepted, "message": check.message,
            **({"unusable_coefficients": retained.unusable_coefficients} if retained.unusable_coefficients else {}),
            **({"inference_failure": retained.inference_failure} if retained.inference_failure is not None else {}),
        }),
        versions=versions(),
        implementation=implementation,
        solver=solver,
        carried_files=carried_files(candidate),
        options=_frozen({
            **retained.computation.options,
            **({"sample_analysis": retained.sample_analysis} if retained.sample_analysis is not None else {}),
            "certification": retained.certification,
        }),
        trace=None if candidate is None else trace(
            candidate, poisson=retained.estimator.variance == PowerVariance(1.),
        ),
        linear=_linear(retained),
        status=retained.status,
        level=retained.level,
        certified=retained.certified,
        degenerate=(certificate.degenerate if certificate is not None else
                    bool(retained.default is not None and getattr(retained.default, "degenerate", False))),
        coverage=_frozen({"label": label.label, "basis": label.basis}),
        estimator=_frozen(retained.estimator.to_dict()),
        sample=_sample(retained),
        formula=_formula(retained),
        covariance=None
        if retained.default is None
        else _frozen(retained.default.to_dict()),
        references=citations.references(retained.estimator),
        requested_start=_requested_start(retained),
        failure=_failure(retained),
    )
