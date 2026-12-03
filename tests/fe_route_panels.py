"""Small deterministic panels for checking which fixed-effect solver runs.

The campaign names keep their declared effect order, handling, slope count,
mean order and presence of zeros. Their row counts are reduced for route tests.
The panels use fixed formulas and supply a fresh frame for every caller.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def arithmetic_effect_mean(fit, data):
    """Reconstruct the paper's arithmetic report on the no-offset reference rows."""
    beta = fit.coef()
    index = data.loc[:, beta.index].to_numpy() @ beta.to_numpy()
    for block, effects in fit.fixef().items():
        index += data[block].map(effects).to_numpy()
    return np.exp(index)


@dataclass(frozen=True)
class PanelSpec:
    layout: str
    effects: tuple[str, ...]
    slopes: int = 2
    omega: float = 1.0
    cancel: str | None = None
    zero_period: int | None = None


PAIR_FIRST = ("pair", "ot", "dt")
PAIR_LAST = ("ot", "dt", "pair")
TWO = ("ot", "dt")
PAIR = ("pair",)
MIXED = ("cohort", "level")

CAMPAIGN_PANELS = {
    "gravity-20-first": PanelSpec("gravity", PAIR_FIRST),
    "gravity-100-last": PanelSpec("gravity", PAIR_LAST, zero_period=6),
    "gravity-500-first": PanelSpec("gravity", PAIR_FIRST),
    "gravity-500-last-7": PanelSpec("gravity", PAIR_LAST, slopes=7),
    "gravity-500-last-10": PanelSpec("gravity", PAIR_LAST, slopes=10, zero_period=6),
    "regular-two-100": PanelSpec("dense", TWO, slopes=7, zero_period=3),
    "weak-two-20": PanelSpec("weak", TWO),
    "unbalanced-three-100": PanelSpec("unbalanced", PAIR_LAST, slopes=7, omega=0.5),
    "harmonic-two-20": PanelSpec("dense", TWO, omega=-1.0),
    "cancelled-100": PanelSpec("gravity", PAIR, cancel="pair", zero_period=6),
    "cancelled-500": PanelSpec("gravity", PAIR, slopes=7, cancel="pair"),
    "cancelled-unbalanced-20": PanelSpec("unbalanced", PAIR, omega=-1.0, cancel="pair"),
    "mixed-gravity-100": PanelSpec(
        "gravity", PAIR_LAST, slopes=7, cancel="pair", zero_period=6
    ),
    "mixed-many-levels-20": PanelSpec("many-levels", MIXED, cancel="cohort"),
    "joint-one-few-20": PanelSpec("one-way", PAIR, slopes=1, omega=-1.0),
    "joint-one-unbalanced-100": PanelSpec("unbalanced", PAIR, slopes=7, omega=0.5),
    "joint-two-balanced-20": PanelSpec("gravity", TWO, slopes=10, omega=0.5),
    "joint-two-unbalanced-100": PanelSpec("unbalanced", TWO, slopes=1, omega=0.5),
    "cancelled-one-few-100": PanelSpec(
        "one-way", PAIR, slopes=10, omega=0.5, cancel="pair"
    ),
    "mixed-two-unbalanced-20": PanelSpec(
        "unbalanced", TWO, slopes=1, omega=0.5, cancel="ot"
    ),
    "mixed-three-unbalanced-100": PanelSpec(
        "unbalanced", PAIR_LAST, slopes=7, omega=0.5, cancel="pair"
    ),
    "mixed-two-balanced-500": PanelSpec(
        "mixed-balanced", MIXED, slopes=10, cancel="cohort"
    ),
}

ADDITIONAL_PANELS = {
    "no-fixed-effects": PanelSpec("rectangular", ()),
    "state-by-date": PanelSpec("state-date", ("unit", "state_date")),
    "dense-two-way": PanelSpec("dense", TWO),
    "complete-n-by-t": PanelSpec("rectangular", ("unit", "date")),
    "additive-three-way": PanelSpec("three-way", ("a", "b", "c")),
    "additive-four-way": PanelSpec("four-way", ("a", "b", "c", "d")),
    "gravity-diagonal-omitted": PanelSpec("off-diagonal", PAIR_LAST),
    # A single observation per ordered pair gives Jochmans its directed layout.
    "directed-no-diagonal": PanelSpec("directed", ("origin", "destination")),
    "nested-blocks": PanelSpec("nested", ("unit", "state", "date")),
    "aliased-blocks": PanelSpec("nested", ("unit", "unit_alias", "date")),
    "sparse-network": PanelSpec("network", ("left", "right")),
}

ROUTING_PANELS = CAMPAIGN_PANELS | ADDITIONAL_PANELS

DENSE_GRID = (("ot", "dt", "repeat"), (6, 7, 3))
CROSSED_GRIDS = {
    "rectangular": (("unit", "date"), (8, 5)),
    "dense": DENSE_GRID,
    "weak": DENSE_GRID,
    "three-way": (("a", "b", "c"), (4, 5, 3)),
    "four-way": (("a", "b", "c", "d"), (3, 3, 3, 3)),
    "one-way": (("pair", "repeat"), (5, 9)),
    "many-levels": (("cohort", "level", "repeat"), (5, 21, 2)),
    "mixed-balanced": (("cohort", "level", "repeat"), (5, 8, 2)),
}


def _cross(*levels):
    return np.indices(levels).reshape(len(levels), -1)


def _gravity(layout):
    origin, destination, year = _cross(6, 6, 5)
    keep = np.ones(origin.size, dtype=bool)
    if layout == "off-diagonal":
        keep = origin != destination
    if layout == "unbalanced":
        keep = (origin + 2 * destination + 3 * year) % 7 > 1
    origin, destination, year = origin[keep], destination[keep], year[keep]
    return {
        "origin": origin,
        "destination": destination,
        "year": year,
        "pair": 6 * origin + destination,
        "ot": 5 * origin + year,
        "dt": 5 * destination + year,
    }


def _groups(layout):
    if layout in CROSSED_GRIDS:
        names, sizes = CROSSED_GRIDS[layout]
        return dict(zip(names, _cross(*sizes), strict=True))
    if layout in {"gravity", "unbalanced", "off-diagonal"}:
        return _gravity(layout)
    if layout in {"state-date", "nested"}:
        unit, date = _cross(12, 5)
        state = unit // 3
        return {
            "unit": unit,
            "unit_alias": 7 * unit + 3,
            "date": date,
            "state": state,
            "state_date": 5 * state + date,
        }
    if layout == "directed":
        origin, destination = _cross(7, 7)
        keep = origin != destination
        return {"origin": origin[keep], "destination": destination[keep]}
    if layout == "network":
        left, right = _cross(8, 8)
        keep = np.isin((right - left) % 8, (0, 1, 3))
        return {"left": left[keep], "right": right[keep]}
    raise ValueError(f"Unknown fixed-effect test layout {layout!r}")


def slope_names(spec):
    return tuple(f"x{j}" for j in range(1, spec.slopes + 1))


def routing_panel(name):
    """Return a new data frame with the named topology and testing columns."""
    spec = ROUTING_PANELS[name]
    groups = _groups(spec.layout)
    rows = np.arange(len(next(iter(groups.values()))))
    slopes = np.column_stack(
        [
            ((rows * rows * j + rows * (j * j + 11) + 17 * j) % 103 - 51) / 32.0
            for j in range(1, spec.slopes + 1)
        ]
    )
    if spec.layout == "weak":
        slopes[:, 0] = slopes[:, 0] / 1024.0 + groups["ot"] / 8.0
    coefficients = (-1.0) ** np.arange(spec.slopes) / (
        16.0 * np.arange(1, spec.slopes + 1)
    )
    outcome = 1.875 + slopes @ coefficients + ((29 * rows + 13) % 31 - 15) / 64.0
    for position, effect in enumerate(spec.effects):
        outcome += ((3 * groups[effect] + position) % 7 - 3) / 32.0
    if spec.zero_period is not None:
        zero_index = rows + 3 * groups.get("origin", 0)
        outcome[(zero_index + 2) % spec.zero_period == 0] = 0.0
    data = pd.DataFrame(slopes, columns=slope_names(spec))
    return data.assign(
        **groups,
        y=outcome,
        row_id=rows,
        weight=1.0 + rows % 4 / 4.0,
        offset=(rows % 7 - 3) / 32.0,
    )


def routing_formula(name, *, effects=None):
    """Use the declared effect order, or an explicit order for a route test."""
    spec = ROUTING_PANELS[name]
    selected = spec.effects if effects is None else effects
    formula = "y ~ " + " + ".join(slope_names(spec))
    return formula + " | " + " + ".join(selected) if selected else formula
