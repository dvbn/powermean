"""Admission and ownership of the joint IOLS rank projection."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from powermean.data.collinearity import (
    COLLINEAR,
    PIVOT_TOL,
    CollinearityProblem,
    analyze_collinearity,
)
from powermean.fe.absorb_numeric import prepare_weights
from powermean.fe.groups import encode_blocks
from powermean.interface import sample as sample_module
from powermean.interface.cancelled_selection import default_diagnostic
from powermean.model.variance import PowerVariance
from powermean.solve.iols import absorbed_fit
from powermean.solve.iols.absorbed_projection import EffectSpace, ModelSpace, RankFactor
from powermean.solve.iols.absorbed_schur import ConditionalProjection
from powermean.solve.iols.absorbed_terminal import endpoint


@pytest.fixture
def design():
    # The existing seed-168 conditional geometry, now in the exact unit metric.
    rng = np.random.default_rng(168)
    groups = tuple(rng.integers(size, size=12000) for size in (31, 47, 17))
    grouping = encode_blocks(groups, names=("a", "b", "c"))
    x, noise = rng.standard_normal((2, len(groups[0])))
    return grouping, x + 2, noise


def rank_pair(grouping, values):
    problem = CollinearityProblem(
        np.column_stack(values),
        tuple(f"x{j}" for j in range(len(values))),
        grouping.positions,
        grouping,
    )
    controls = default_diagnostic()
    factor = RankFactor()
    old = analyze_collinearity(problem, controls, mode="drop", near=True)
    new = analyze_collinearity(
        problem, controls, mode="drop", near=True, _project=factor
    )
    assert new.status == old.status == "complete"
    assert new.reasons == old.reasons
    assert new.absorption is not None and old.absorption is not None
    return factor, new, old


def test_rank_factor_gauge_and_fresh_means(design):
    grouping, x, noise = design
    owner, projected, cold = rank_pair(grouping, (x, noise))
    assert owner.accepted
    assert owner.effects.conditional.primary == 1
    assert projected.absorption.operators == 0 < cold.absorption.operators
    assert projected.fresh.maximum <= projected.targets.effective
    for got, reference in zip(
        projected.absorption.state.coefficients,
        cold.absorption.state.coefficients,
        strict=True,
    ):
        np.testing.assert_allclose(got, reference, rtol=0, atol=2e-10)
    np.testing.assert_allclose(
        projected.absorption.residual, cold.absorption.residual, rtol=0, atol=2e-10
    )


def test_joint_preparation_consumes_one_factor_and_design_batch(design, monkeypatch):
    grouping, x, noise = design
    frame = pd.DataFrame(dict(y=np.exp(0.1 * x), x=x, z=noise))
    for block in grouping.blocks:
        frame[block.name] = block.codes
    ranks, factors = [], []
    original_rank = sample_module._Fresh.collinearity
    original_factor = ConditionalProjection.prepare

    def collinearity(self, *args, **kwargs):
        result = original_rank(self, *args, **kwargs)
        ranks.append(result.analysis)
        return result

    def factor(cls, *args, **kwargs):
        found = original_factor(*args, **kwargs)
        factors.append(found)
        return found

    def unexpected_projection(*args, **kwargs):
        raise AssertionError("fitting must consume the admitted residualized design")

    monkeypatch.setattr(sample_module._Fresh, "collinearity", collinearity)
    monkeypatch.setattr(ConditionalProjection, "prepare", classmethod(factor))
    monkeypatch.setattr(EffectSpace, "project", unexpected_projection)
    (sample, _, space), _ = absorbed_fit._sample(
        "y ~ x + z | a + b + c",
        frame,
        {"vcov": "robust"},
        1.0,
        PowerVariance(1.0),
        sample_analysis="light",
        allow_fast=True,
        factor_fe=True,
    )
    assert len(ranks) == len(factors) == 1
    assert factors[0] is not None and space.effects.conditional is factors[0]
    assert ranks[0].problem.grouping is sample.grouping
    assert ranks[0].absorption.operators == 0
    assert sample.active_names == ("x", "z")
    assert (space.rank_offers, space.rank_reused) == (2, 2)


@pytest.mark.parametrize("scale,reason", [(0.25, COLLINEAR), (4.0, None)])
def test_near_pivot_declines_to_the_original_decision(design, scale, reason):
    grouping, x, noise = design
    owner, candidate, cold = rank_pair(
        grouping, (x, x + scale * np.sqrt(PIVOT_TOL) * noise)
    )
    assert owner.effects.conditional is not None
    assert not owner.accepted
    assert candidate.reasons == (None, reason)
    assert candidate.absorption.operators == cold.absorption.operators > 0
    assert candidate.absorption.residual.tobytes() == cold.absorption.residual.tobytes()


def test_vanishing_block_component_declines(design):
    grouping, x, _ = design
    groups = np.column_stack([block.codes for block in grouping.blocks])
    _, first, inverse, counts = np.unique(
        groups, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    duplicate = np.flatnonzero(counts > 1)[0]
    i, j = np.flatnonzero(inverse == duplicate)[:2]
    assert i == first[duplicate]
    values = np.zeros_like(x)
    values[i], values[j] = 1.0, -1.0 + 2.0**-42
    owner, candidate, cold = rank_pair(grouping, (values,))
    assert owner.effects.conditional is not None
    assert not owner.accepted
    assert candidate.absorption.operators == cold.absorption.operators == 0
    assert candidate.absorption.residual.tobytes() == values[:, None].tobytes()


def test_changed_endpoint_metric_builds_its_own_factor(design, monkeypatch):
    grouping, x, _ = design
    owner = RankFactor()
    owner.project(prepare_weights(grouping, np.ones(len(x))), x[:, None])
    fit_space = ModelSpace(np.empty((len(x), 0)), owner.effects)
    original_factor = ConditionalProjection.prepare
    built = []

    def factor(cls, groups, mass, weight, *, fallbacks):
        found = original_factor(groups, mass, weight, fallbacks=fallbacks)
        built.append((weight, found))
        return found

    monkeypatch.setattr(ConditionalProjection, "prepare", classmethod(factor))
    curvature = 1.0 + 0.01 * (np.arange(len(x)) % 2)
    point = SimpleNamespace(
        rows=SimpleNamespace(
            score=np.zeros(len(x)),
            observed_curvature=curvature,
            fisher_curvature=curvature,
        )
    )
    sample = SimpleNamespace(data=SimpleNamespace(weights=None))
    inference, residual = endpoint(sample, fit_space, point, None, 1e-8)
    assert inference is None and residual == 0
    assert len(built) == 1
    weight, factor = built[0]
    np.testing.assert_array_equal(weight, curvature)
    assert factor is not None and factor is not owner.effects.conditional
