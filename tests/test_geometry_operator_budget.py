"""Public-fit regression for an optional reservation larger than the dense one."""

from dataclasses import replace

import numpy as np
import pandas as pd

import powermean as pm
from powermean.fe.cancel import cancel_structure
from powermean.fe.geometry_gram import geometry_budget, reserve_operator_geometry
from powermean.fe.retained import centered_design
from powermean.interface.cancelled_selection import default_cancelled_controls


def test_operator_allowance_declines_to_the_dense_fit():
    rng = np.random.default_rng(3)
    n, levels, slopes = 40000, 1024, 63
    groups = np.repeat(np.arange(n // 5), 5)
    retained = rng.integers(0, levels, size=n)
    retained[:levels] = np.arange(levels)
    raw = rng.normal(size=(n, slopes))
    names = [f"x{j}" for j in range(slopes)]
    frame = pd.DataFrame(raw, columns=names)
    frame["g"], frame["f"] = groups, retained
    outcomes = rng.poisson(
        np.exp(0.05 * raw[:, 0] + rng.normal(scale=0.2, size=levels)[retained])
    )
    frame["y"] = outcomes
    kept = np.repeat(outcomes.reshape(-1, 5).sum(axis=1) > 0, 5)
    structure = cancel_structure(groups[kept], (retained[kept],))
    design = centered_design(
        structure, np.column_stack([np.ones(int(kept.sum())), raw[kept]])
    )
    limit = geometry_budget(design).prospective_bytes + 1
    assert (
        reserve_operator_geometry(
            design, 1 << 40, n_kept=0, n_dependent=0
        ).prospective_bytes
        > limit
    )
    del design, structure
    result = pm.fit(
        "y ~ " + " + ".join(names) + " | g + f",
        frame,
        cancel="g",
        tau=1.0,
        solver_options={
            "controls": replace(default_cancelled_controls(), geometry_bytes=limit)
        },
    )
    assert result.success
    assert result.certificate is None
    assert result.provenance.status == "converged"
    assert result.sample.count == int(kept.sum())
    assert np.isfinite(result.coef().to_numpy()).all()
    assert np.isfinite(result.vcov().to_numpy()).all()
    assert np.isfinite(result.predict().to_numpy()).all()
