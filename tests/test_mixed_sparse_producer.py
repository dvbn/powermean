"""MIXABS part 1: the sparse producer of mixed and cancelled solves (#52, #54).

The sparse ``H`` must reproduce the actual normal and transpose actions of
``CancelledState``; the factor must use safe pivots on the actual ``H`` (the
reviewer's two-row signed-pivot control); the route must keep the selected root
(the multiple-root control of #23) and agree with the dense route; every decline
returns the dense route's result.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.fe.cancel import cancel_structure
from powermean.fe.retained import CenteredDesign, centered_design
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance, Variance
from powermean.solve import cancelled_attempt as attempt
from powermean.solve import cancelled_certificate as certificate
from powermean.solve import cancelled_sparse as cs
from powermean.solve.factorization import factorize
from powermean.solve.sparse_matrix import SparseMatrix
from powermean.systems.cancelled import cancelled_equations
from powermean.systems.cancelled_sparse import SparseJacobian, sparse_jacobian

FORMULA = "y ~ 0 + x1 + x2 | unit + firm"


def _design(
    seed: int, n_blocks: int, slopes: int
) -> tuple[CenteredDesign, np.ndarray[Any, np.dtype[np.intp]], np.random.Generator]:
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(40), rng.integers(1, 6, size=40))
    perm = rng.permutation(group.size)
    blocks = tuple(rng.integers(0, 7 + 3 * b, size=group.size) for b in range(n_blocks))
    structure = cancel_structure(group[perm], tuple(b[perm] for b in blocks))
    design = centered_design(structure, rng.normal(size=(group.size, slopes)))
    # Every slope and all but the first level of each block, as an exact selection.
    columns = [*range(slopes)]
    for start, size in zip(design.block_starts, structure.block_sizes, strict=True):
        columns.extend(range(start + 1, start + size))
    return design, np.asarray(columns, dtype=np.intp), rng


def _expanded(design: CenteredDesign, columns: np.ndarray, v: np.ndarray) -> np.ndarray:
    full = np.zeros(design.n_columns)
    full[columns] = v
    return full


def _matrix(found: SparseJacobian | None) -> SparseMatrix:
    assert found is not None
    return SparseMatrix(
        (found.size, found.size), found.indptr, found.indices, found.data
    )


@pytest.mark.parametrize(
    "variance",
    [
        PowerVariance(1.0),
        PowerVariance(1.5),
        PowerVariance(2.0),
        PowerVariance(2.1),
        PowerVariance(0.0),
        NB2Variance(0.7),
    ],
    ids=["tau1", "tau1.5", "tau2", "tau2.1", "tau0", "nb2"],
)
@pytest.mark.parametrize(("n_blocks", "slopes"), [(1, 2), (2, 3), (1, 0)])
def test_sparse_jacobian_reproduces_normal_and_transpose_actions(
    variance: Variance, n_blocks: int, slopes: int
) -> None:
    design, columns, rng = _design(17 + 3 * n_blocks + slopes, n_blocks, slopes)
    n = design.structure.n_rows
    z = rng.gamma(2.0, 1.0, size=n) * (rng.random(n) > 0.15)
    theta = 0.2 * rng.normal(size=design.n_columns)
    offset = rng.normal(size=n)
    group = design.structure.cancel_codes
    offset -= (np.bincount(group, offset) / np.bincount(group))[group]
    state = cancelled_equations(
        design,
        z,
        theta,
        variance=variance,
        centered_offset=offset,
        obs_weights=rng.uniform(0.5, 2.0, size=n),
    )
    found = sparse_jacobian(design, state.k, state.pi, columns, pair_limit=10**9)
    assert found is not None
    for _ in range(5):
        v = rng.normal(size=columns.size)
        full = _expanded(design, columns, v)
        normal = state.jac_vec(full)[columns]
        adjoint = state.jac_t_vec(full)[columns]
        scale = max(np.abs(normal).max(), np.abs(adjoint).max(), 1.0)
        assert np.abs(found.matvec(v) - normal).max() <= 1e-12 * scale
        assert np.abs(found.rmatvec(v) - adjoint).max() <= 1e-12 * scale
        symmetric = state.jac_symmetric_vec(full)[columns]
        assert np.abs(symmetric - 0.5 * (normal + adjoint)).max() <= 1e-12 * scale
    if not isinstance(variance, PowerVariance) or variance.tau != 1.0:
        dense = found.toarray()
        assert np.abs(dense - dense.T).max() > 0  # the actual H is not symmetric


def test_sparse_jacobian_respects_pair_limit() -> None:
    design, columns, rng = _design(5, 1, 2)
    state = cancelled_equations(
        design,
        rng.gamma(2.0, 1.0, size=design.structure.n_rows),
        np.zeros(design.n_columns),
        variance=PowerVariance(1.5),
    )
    assert sparse_jacobian(design, state.k, state.pi, columns, pair_limit=1) is None


def test_two_row_signed_pivot_control() -> None:
    """Codex #54 item 3: the raw retained diagonal is zero, the actual H is 1/4.

    One two-row group, tau = 0, y = (2, 15/4), centered offset (-log 2, log 2), no
    weight, and the indicator of the first row as the only retained effect. At
    theta = 0, pi = (1, 16)/17 and k = (0, 17/2) exactly. Eliminating that retained
    block on its own diagonal would divide by zero; the producer factors the actual
    H, whose single entry is 1/4.
    """
    structure = cancel_structure(np.array([0, 0]), (np.array([0, 1]),))
    design = centered_design(structure, np.zeros((2, 0)))
    log2 = float(np.log(2.0))
    state = cancelled_equations(
        design,
        np.array([2.0, 3.75]),
        np.zeros(design.n_columns),
        variance=PowerVariance(0.0),
        centered_offset=np.array([-log2, log2]),
    )
    np.testing.assert_allclose(state.pi, [1 / 17, 16 / 17], rtol=1e-15)
    np.testing.assert_allclose(state.k, [0.0, 8.5], rtol=0, atol=1e-14)
    raw_diagonal = float(state.k[0])  # Z'KZ on the kept indicator
    assert abs(raw_diagonal) <= 1e-15
    columns = np.array([design.block_starts[0]], dtype=np.intp)
    found = sparse_jacobian(design, state.k, state.pi, columns, pair_limit=10)
    assert found is not None
    np.testing.assert_allclose(found.toarray(), [[0.25]], rtol=1e-14)
    factor = cs.sparse_factorize(_matrix(found), 1e-13)
    assert factor is not None
    np.testing.assert_allclose(factor.solve(np.array([1.0])), [4.0], rtol=1e-14)
    np.testing.assert_allclose(
        factor.solve_transpose(np.array([1.0])), [4.0], rtol=1e-14
    )


def _random_system(seed: int, size: int = 30) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(size, size)) * (rng.random((size, size)) < 0.2)
    dense += np.diag(rng.uniform(1.0, 3.0, size=size) * rng.choice([-1, 1], size))
    return dense


def _stored(dense: np.ndarray) -> SparseMatrix:
    rows, cols = np.nonzero(dense.T)
    indptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=len(dense)))))
    return SparseMatrix(
        dense.shape,
        indptr.astype(np.intp),
        cols.astype(np.intp),
        dense.T[rows, cols].astype(np.float64),
    )


def test_sparse_factor_matches_dense_route_and_true_transpose() -> None:
    dense = _random_system(3)
    factor = cs.sparse_factorize(_stored(dense), 1e-13)
    assert factor is not None
    reference = factorize(dense, 1e-13)
    rhs = np.random.default_rng(4).normal(size=(30, 3))
    np.testing.assert_allclose(factor.solve(rhs), reference.solve(rhs), rtol=1e-11)
    np.testing.assert_allclose(
        factor.solve_transpose(rhs), np.linalg.solve(dense.T, rhs), rtol=1e-11
    )
    np.testing.assert_allclose(factor.ds, reference.ds, rtol=0, atol=0)
    assert 0.1 < factor.rcond / reference.rcond < 10.0


def test_sparse_factor_declines_singular_and_ill_conditioned() -> None:
    dense = _random_system(5)
    dense[:, 3] = dense[:, 4]
    assert cs.sparse_factorize(_stored(dense), 1e-13) is None
    zero = _random_system(6)
    zero[7, :] = 0.0
    assert cs.sparse_factorize(_stored(zero), 1e-13) is None
    assert cs.sparse_factorize(_stored(_random_system(7)), 0.999) is None


def test_backward_error_failure_solves_with_dense_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense = _random_system(8)
    factor = cs.sparse_factorize(_stored(dense), 1e-13)
    assert factor is not None
    monkeypatch.setattr(cs, "BACKWARD_ERROR", -1.0)
    rhs = np.arange(30.0)
    reference = factorize(dense, -np.inf)
    np.testing.assert_array_equal(factor.solve(rhs), reference.solve(rhs))
    assert "dense" in factor._held


def test_curvature_proves_positive_pivots_or_declines() -> None:
    rng = np.random.default_rng(9)
    base = rng.normal(size=(30, 30)) * (rng.random((30, 30)) < 0.2)
    spd = base @ base.T + 30.0 * np.eye(30)
    skew = rng.normal(size=(30, 30)) * (rng.random((30, 30)) < 0.1)
    actual = spd + (skew - skew.T)  # nonsymmetric with a positive symmetric part
    factor = cs.sparse_factorize(_stored(actual), 1e-13)
    assert factor is not None
    score = rng.normal(size=30)
    found = cs.sparse_curvature(factor, score)
    assert found is not None
    assert found.positive_definite
    expected = float(np.sqrt(score @ np.linalg.solve(spd, score)))
    assert found.scaled_score == pytest.approx(expected, rel=1e-12)
    indefinite = actual - 60.0 * np.eye(30)
    other = cs.sparse_factorize(_stored(indefinite), 1e-13)
    assert other is not None
    assert cs.sparse_curvature(other, score) is None


def test_pilot_solve_matches_dense_symmetric_solve_or_declines() -> None:
    rng = np.random.default_rng(10)
    base = rng.normal(size=(30, 30)) * (rng.random((30, 30)) < 0.2)
    spd = base @ base.T + np.eye(30)
    rhs = rng.normal(size=30)
    found = cs.positive_definite_solve(_stored(spd), rhs, 1e-13)
    assert found is not None
    np.testing.assert_allclose(found, np.linalg.solve(spd, rhs), rtol=1e-11)
    assert (
        cs.positive_definite_solve(_stored(spd - 5.0 * np.eye(30)), rhs, 1e-13) is None
    )


# ------------------------------------------------------------------ public fits


def _always(matrix: SparseJacobian) -> bool:
    """A fill prediction that always prefers the sparse factor."""
    return matrix.size >= 0


@pytest.fixture
def forced_sparse(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Take the sparse producer at every size, and count its factors and solves."""
    counts = {"factor": 0, "pilot": 0}
    factor, pilot = cs.sparse_factorize, cs.positive_definite_solve

    def counted_factor(matrix: SparseMatrix, rcond_min: float) -> Any:
        counts["factor"] += 1
        return factor(matrix, rcond_min)

    def counted_pilot(matrix: SparseMatrix, rhs: Any, rcond_min: float) -> Any:
        counts["pilot"] += 1
        return pilot(matrix, rhs, rcond_min)

    monkeypatch.setattr(cs, "SPARSE_MIN_RETAINED", 0)
    monkeypatch.setattr(cs, "prefers_sparse", _always)
    monkeypatch.setattr(certificate, "sparse_factorize", counted_factor)
    monkeypatch.setattr(attempt, "positive_definite_solve", counted_pilot)
    return counts


def test_issue23_multiple_root_control_keeps_selected_root(
    forced_sparse: dict[str, int],
) -> None:
    """#23: the Gamma-initialized root (x = 7.64206651) is kept on the sparse route."""
    x = np.array([-3.0, 1.0, 2.0, -0.1, 0.1] * 4)
    y = np.array([1e-8, 100.0, 1e-8, 0.1, 50.0] * 4)
    g = np.repeat(np.arange(8), [3, 2] * 4)
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pm.fit(
            "y ~ x | g",
            df,
            certification="full",
            omega=1.0,
            tau=1.5,
            cancel="g",
            cluster="g",
            ssc="none",
        )
    assert fit.provenance.certified
    np.testing.assert_allclose(fit.coef().to_numpy(), [7.64206651], rtol=0, atol=1e-7)
    assert forced_sparse["factor"] > 0
    assert forced_sparse["pilot"] > 0


def _panel(seed: int, firms: int, units: int, banded: bool) -> pd.DataFrame:
    """Codex's #52 recipe (NumPy default_rng, row order as generated)."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), 4)
    row = np.arange(4 * units)
    firm = row % firms
    rng.shuffle(firm)
    if banded:
        bridge = (unit % 20 == 0) & (row % 4 == 3)
        local = (unit + np.tile([0, 1, 3, 7], units)) % firms
        firm = np.where(bridge, firm, local)
    x1, x2 = rng.normal(size=(2, 4 * units))
    eta = 0.3 + 0.14 * x1 - 0.1 * x2 + rng.normal(0.0, 0.12, units)[unit]
    eta += rng.normal(0.0, 0.13, firms)[firm] + rng.normal(0.0, 0.18, 4 * units)
    return pd.DataFrame(
        {
            "row_id": row,
            "y": np.exp(eta),
            "x1": x1,
            "x2": x2,
            "unit": unit,
            "firm": firm,
        }
    )


@pytest.mark.parametrize("tau", [1.0, 1.5, 2.1])
def test_forced_sparse_route_agrees_with_dense_route(
    tau: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _panel(11, 60, 150, banded=False)
    options: dict[str, Any] = {
        "omega": 1.0,
        "tau": tau,
        "cluster": "unit",
        "ssc": "none",
    }
    dense = pm.fit(FORMULA, frame, cancel="unit", **options)
    monkeypatch.setattr(cs, "SPARSE_MIN_RETAINED", 0)
    monkeypatch.setattr(cs, "prefers_sparse", _always)
    sparse = pm.fit(FORMULA, frame, cancel="unit", **options)
    assert dense.provenance.status == "converged"
    assert sparse.provenance.status == "converged"
    np.testing.assert_allclose(
        sparse.coef().to_numpy(), dense.coef().to_numpy(), rtol=1e-10
    )
    np.testing.assert_allclose(
        sparse.vcov().to_numpy(), dense.vcov().to_numpy(), rtol=1e-9
    )


def _route_matrix(frame: pd.DataFrame) -> SparseJacobian:
    structure = cancel_structure(frame["unit"].to_numpy(), (frame["firm"].to_numpy(),))
    design = centered_design(structure, frame[["x1", "x2"]].to_numpy())
    state = cancelled_equations(
        design,
        frame["y"].to_numpy(),
        np.zeros(design.n_columns),
        variance=PowerVariance(1.5),
    )
    columns = np.array(
        [0, 1, *range(design.block_starts[0] + 1, design.n_columns)], dtype=np.intp
    )
    found = sparse_jacobian(design, state.k, state.pi, columns, pair_limit=10**9)
    assert found is not None
    return found


def test_codex_equal_size_panels_route_by_predicted_fill() -> None:
    """#52: same size and density; the banded graph is sparse, the random one fills."""
    banded = _route_matrix(_panel(3101, 4000, 5000, banded=True))
    random = _route_matrix(_panel(3101, 4000, 5000, banded=False))
    assert banded.size == random.size == 4001
    assert cs.prefers_sparse(banded)
    assert not cs.prefers_sparse(random)


def test_codex_banded_panel_matches_dense_route_values() -> None:
    """The 4,000-firm banded panel on the sparse route, against the dense route.

    The reference is the dense route's fit at the review base ddd4e02 (coefficients
    and the full observed unit-cluster covariance, SSC none), read as float hex.
    """
    frame = _panel(3101, 4000, 5000, banded=True)
    fit = pm.fit(
        FORMULA,
        frame,
        omega=1.0,
        tau=1.5,
        cluster="unit",
        bread="observed",
        ssc="none",
        cancel="unit",
    )
    assert fit.provenance.status == "converged"
    coef = [float.fromhex(v) for v in ("0x1.1718e813ba4d2p-3", "-0x1.a24535747f724p-4")]
    vcov = [
        float.fromhex(v)
        for v in (
            "0x1.206509d2cbe76p-19",
            "0x1.2b7b4d67e4518p-24",
            "0x1.2b7b4d67e4518p-24",
            "0x1.26d321e3b0862p-19",
        )
    ]
    np.testing.assert_allclose(fit.coef().to_numpy(), coef, rtol=1e-9)
    np.testing.assert_allclose(fit.vcov().to_numpy().ravel(), vcov, rtol=1e-8)


def test_route_skips_assembly_where_the_structure_allows_a_dense_h(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long groups on two crossed retained blocks: nothing is assembled."""
    pair = np.repeat(np.arange(30), 10)
    origin = np.repeat(np.arange(30) // 6, 10) * 10 + np.tile(np.arange(10), 30)
    destination = np.repeat(np.arange(30) % 6, 10) * 10 + np.tile(np.arange(10), 30)
    structure = cancel_structure(pair, (origin, destination))
    design = centered_design(structure, np.ones((300, 1)) * np.arange(300)[:, None])
    calls: list[int] = []

    def spy(*args: Any, **kwargs: Any) -> SparseJacobian | None:
        calls.append(1)
        return sparse_jacobian(*args, **kwargs)

    monkeypatch.setattr(cs, "SPARSE_MIN_RETAINED", 0)
    monkeypatch.setattr(cs, "sparse_jacobian", spy)
    columns = np.arange(1, design.n_columns, dtype=np.intp)
    assert cs.possible_entries(design) > 0.125 * columns.size**2
    k = np.ones(300)
    assert cs.sparse_route(design, k, None, columns) is None
    assert not calls


def test_short_group_correction_on_forced_sparse_route(
    forced_sparse: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The correction takes the dense factor of the same H; results match dense."""
    rng = np.random.default_rng(1207)
    pair = np.repeat(np.arange(49), 5)
    period = np.tile(np.arange(5), 49)
    x1, x2 = rng.normal(size=(2, pair.size))
    origin, destination = (pair // 7) * 5 + period, (pair % 7) * 5 + period
    mu = np.exp(0.3 + 0.25 * x1 - 0.2 * x2 + 0.1 * np.sin(origin))
    frame = pd.DataFrame(
        {
            "y": rng.gamma(shape=3.0, scale=mu / 3.0),
            "x1": x1,
            "x2": x2,
            "pair": pair,
            "ot": origin,
            "dt": destination,
        }
    )
    options: dict[str, Any] = {
        "omega": 1.0,
        "tau": 1.5,
        "cancel": "pair",
        "bias_correction": "short_group",
        "certification": "full",
    }
    monkeypatch.setattr(cs, "PREDICTED_DENSITY", 1e9)
    sparse = pm.fit("y ~ x1 + x2 | pair + ot + dt", frame, **options)
    assert forced_sparse["factor"] > 0
    monkeypatch.setattr(cs, "SPARSE_MIN_RETAINED", 10**9)
    dense = pm.fit("y ~ x1 + x2 | pair + ot + dt", frame, **options)
    np.testing.assert_allclose(
        sparse.coef().to_numpy(), dense.coef().to_numpy(), rtol=1e-11
    )
    np.testing.assert_allclose(
        sparse.vcov().to_numpy(), dense.vcov().to_numpy(), rtol=1e-10
    )


def test_backward_error_rejects_an_overflowing_scale() -> None:
    """A solution whose scale overflows is not accepted through ``top <= inf``."""
    stored = _stored(np.diag([0.1, 10.0]))
    array = cs._array(stored)
    garbage, rhs = np.array([1e308, 0.0]), np.zeros(2)
    assert not cs._backward_ok(array, garbage, rhs, 10.0)
    assert not cs._backward_ok(
        array, np.column_stack([garbage, garbage]), np.zeros((2, 2)), 10.0
    )
    exact = np.array([1.0, 2.0])
    assert cs._backward_ok(array, exact, np.array([0.1, 20.0]), 10.0)


def test_pilot_solve_declines_a_step_outside_the_binary64_range() -> None:
    """The unscaled step must be finite, or the provider's own solve decides."""
    tiny = np.array([[1e-40, 1e-41], [1e-41, 1e-40]])
    assert (
        cs.positive_definite_solve(_stored(tiny), np.array([1e280, 0.0]), 0.0) is None
    )
    found = cs.positive_definite_solve(_stored(tiny), np.array([1e-40, 0.0]), 0.0)
    assert found is not None
    np.testing.assert_allclose(tiny @ found, [1e-40, 0.0], rtol=1e-12, atol=1e-52)


def test_sparse_factor_declines_on_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optional sparse factor declines on MemoryError; the dense route remains."""

    def exhausted(*_: object, **__: object) -> object:
        raise MemoryError

    monkeypatch.setattr(cs, "factorized", exhausted)
    dense = _random_system(11)
    assert cs.sparse_factorize(_stored(dense), 1e-13) is None
    spd = dense @ dense.T + 30.0 * np.eye(30)
    assert cs.positive_definite_solve(_stored(spd), np.ones(30), 1e-13) is None


def test_accepted_sparse_certificate_defers_its_dense_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    levels = 520
    rng = np.random.default_rng(92345)
    unit = np.repeat(np.arange(levels), 4)
    firm = (unit + np.tile([0, 0, 1, 1], levels)) % levels
    x1, x2 = rng.standard_normal((2, unit.size))
    y = np.exp(0.4 + 0.15 * x1 - 0.1 * x2 + 0.1 * np.sin(firm))
    y[::4] *= 0.8
    y[1::16] = 0
    panel = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit, "firm": firm})
    copies = []
    copy = certificate.dense_copy

    def record(matrix: SparseMatrix) -> FloatArray:
        copies.append(matrix.shape)
        return copy(matrix)

    monkeypatch.setattr(certificate, "dense_copy", record)
    fitted = pm.fit(FORMULA, panel, tau=2.0, certification="full", cancel="unit")
    assert fitted.provenance.certified
    work = {item.name: item.completed for item in fitted._fe.envelope.work.counts}
    assert work["sparse_lu"] == 1
    assert not copies

    diagonal = fitted._fe.envelope.certificate
    first = diagonal.hessian
    assert first is not None
    np.testing.assert_array_equal(diagonal.hessian, first)
    assert copies == [first.shape]

    monkeypatch.setattr(certificate, "sparse_curvature", lambda *_: None)
    fallback = pm.fit(FORMULA, panel, tau=2.0, certification="full", cancel="unit")
    assert fallback.provenance.certified
    assert copies == [first.shape, first.shape]
    np.testing.assert_array_equal(fallback._fe.envelope.certificate.hessian, first)
    assert copies == [first.shape, first.shape]
    np.testing.assert_array_equal(fitted.sample.positions, fallback.sample.positions)
    np.testing.assert_array_equal(fitted.coef().to_numpy(), fallback.coef().to_numpy())
    np.testing.assert_array_equal(fitted.vcov().to_numpy(), fallback.vcov().to_numpy())
