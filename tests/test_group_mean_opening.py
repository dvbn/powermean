"""Exercise the arithmetic joint group-mean opening on the chosen chart."""

import pytest

import powermean as pm
from powermean.solve import newton_profiled
from powermean.testing import threeway_data


@pytest.mark.parametrize("family", ["gamma", "nb2", "interior"])
@pytest.mark.parametrize("pair_first", [True, False])
def test_seed_policy_uses_the_selected_conditional_block(monkeypatch, family, pair_first):
    data = threeway_data("wz2", countries=10, years=3)
    left, right = data.formula.split(" | ")
    effects = right.split(" + ")
    if not pair_first:
        effects = [*effects[1:], effects[0]]
    formula = f"{left} | {' + '.join(effects)}"
    variance = {"variance": pm.NB2(0.5)} if family == "nb2" else {
        "tau": 2.0 if family == "gamma" else 1.5,
    }
    chosen, actual = [], []
    original_chart = newton_profiled.ConditionalSpace.for_problem
    original = newton_profiled.group_mean_state

    def observe_chart(problem, basis):
        chart = original_chart(problem, basis)
        assert chart is not None
        chosen.append(problem.grouping.blocks[chart.block].name)
        return chart

    def observe(problem, *, conditional_block=None):
        assert conditional_block is not None
        blocks = problem.grouping.blocks
        actual.append(blocks[conditional_block].name)
        return original(problem, conditional_block=conditional_block)

    monkeypatch.setattr(
        newton_profiled.ConditionalSpace, "for_problem", staticmethod(observe_chart)
    )
    monkeypatch.setattr(newton_profiled, "group_mean_state", observe)
    fit = pm.fit(formula, data.frame, **variance, omega=1, cluster="pair", ssc="none")
    assert fit.provenance.status in ("verified", "verified_secondary", "converged")
    assert chosen == [effects[0]]
    if pair_first and family != "interior":
        assert actual == []
    elif pair_first:
        assert actual == ["pair"]
    else:
        assert actual == [effects[0]]
