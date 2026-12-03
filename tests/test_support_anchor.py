"""The exact positive-support rank does not depend on the order of the FE terms.

PERFB item 3 (the formula-order cliff, advisor 19#issuecomment-7227696559): the
support check anchored only the first block, and only when that block kept every
level.  With ``ot + dt + pair`` the anchored loop ran past its budget and the
check fell back to the full elimination of every distinct row (75% of a 20,250-row
tau 2.1 fit, 17 s against 1.6 s for ``pair + ot + dt``).  The anchor is now the
block with the most coordinates; the rank is the same exact integer.
"""

import itertools
from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import powermean as pm
from powermean.fe import certificate_basis as cb
from powermean.fe.certificate_basis import (
    CertificateBasis,
    SupportCheck,
    certificate_basis,
    positive_support,
)
from powermean.fe.groups import Grouping, encode_blocks
from powermean.results.result import Result
from powermean.testing import threeway_data


def _panel(
    rng: np.random.Generator, countries: int, dates: int, fourth: bool
) -> dict[str, npt.NDArray[np.int64]]:
    o, d = np.meshgrid(np.arange(countries), np.arange(countries), indexing="ij")
    off = o != d
    o, d = o[off], d[off]
    t = np.tile(np.arange(dates), o.size)
    o, d = np.repeat(o, dates), np.repeat(d, dates)
    keep = rng.random(o.size) > rng.uniform(0.0, 0.4)
    blocks = {
        "pair": (o * countries + d)[keep],
        "ot": (o * dates + t)[keep],
        "dt": (d * dates + t)[keep],
    }
    if fourth:
        blocks["k"] = rng.integers(0, 3, int(keep.sum()))
    return blocks


def _groupings(seed: int) -> list[Grouping]:
    rng = np.random.default_rng(seed)
    found = []
    for countries, dates, fourth in ((4, 3, False), (6, 2, False), (5, 3, True)):
        blocks = _panel(rng, countries, dates, fourth)
        for order in itertools.permutations(blocks):
            labels = {name: [f"{name}{v}" for v in blocks[name]] for name in order}
            found.append(encode_blocks(labels))
    return found


def _eliminated(basis: CertificateBasis, mask: npt.NDArray[np.bool_]) -> int:
    distinct = cb._distinct(basis.grouping, mask)
    pivots, _ = cb.eliminate(cb._row_columns(row, basis.positions) for row in distinct)
    return len(pivots)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_support_rank_is_the_eliminated_rank_in_every_order(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    checked = 0
    for grouping in _groupings(seed):
        basis = certificate_basis(grouping)
        if basis.route != "elimination":
            continue
        for share in (0.05, 0.3, 0.6):
            mask = rng.random(grouping.n_rows) > share
            if not mask.any() or mask.all():
                continue
            found = positive_support(basis, mask)
            assert found.rank == _eliminated(basis, mask)
            assert found.eliminated
            checked += 1
    assert checked >= 30


def test_a_head_level_without_a_row_is_anchored_too() -> None:
    # The first block keeps every level, but the mask leaves one level without a row:
    # the first-block loop declines, and the anchors give the same exact rank.
    blocks = _panel(np.random.default_rng(7), 5, 3, False)
    grouping = encode_blocks({k: [f"{k}{v}" for v in blocks[k]] for k in blocks})
    basis = certificate_basis(grouping)
    mask = np.ones(grouping.n_rows, dtype=bool)
    mask[grouping.blocks[0].codes == 0] = False
    mask[1::7] = False
    distinct = cb._distinct(grouping, mask)
    mapped = tuple(
        column[codes] for column, codes in zip(basis.positions, distinct.T, strict=True)
    )
    assert cb._operational_rows(mapped, basis.positions[0].size, None) is False
    assert positive_support(basis, mask).rank == _eliminated(basis, mask)


def test_the_anchored_rank_declines_past_its_budget() -> None:
    blocks = _panel(np.random.default_rng(3), 6, 3, False)
    grouping = encode_blocks(
        {k: [f"{k}{v}" for v in blocks[k]] for k in ("ot", "dt", "pair")}
    )
    basis = certificate_basis(grouping)
    distinct = cb._distinct(grouping, np.arange(grouping.n_rows) % 5 > 0)
    assert cb._anchored_support(basis.positions, distinct, 0) is None
    assert cb._anchored_support(basis.positions, distinct, 10**9) == _eliminated(
        basis, np.arange(grouping.n_rows) % 5 > 0
    )


def _arrays(fit: Result) -> list[npt.NDArray[np.uint64]]:
    # Each value converted on its own type: pandas-stubs 3 types a list that mixes
    # Series and DataFrame as OpsMixin, which has no to_numpy.
    found = [
        fit.coef().to_numpy(),
        fit.vcov().to_numpy(),
        fit.se().to_numpy(),
        fit.predict().to_numpy(),
        *(effects.to_numpy() for effects in fit.fixef().values()),
    ]
    return [np.ascontiguousarray(v).view(np.uint64) for v in found]


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("order", ["pair_first", "pair_last"])
def test_a_root_fit_anchors_the_largest_block_in_either_order(
    monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    data = threeway_data("wz2", countries=20, years=5)
    formula = data.formula
    if order == "pair_last":
        slopes, terms = formula.split("|")
        first, *rest = (t.strip() for t in terms.split("+"))
        formula = f"{slopes}| {' + '.join([*rest, first])}"
    with pytest.MonkeyPatch.context() as patch:
        # The full elimination of every distinct row: the exact rank by definition.
        patch.setattr(cb, "_anchored_support", lambda *_a: None, raising=False)
        reference = pm.fit(formula, data.frame, omega=1.0, tau=2.5, cluster="pair", certification="full")
    checks: list[SupportCheck] = []
    work: list[str] = []
    inside = [False]
    original_check, original_eliminate = cb._positive_support, cb.eliminate
    original_rows = cb._operational_rows

    def check(basis: CertificateBasis, mask: npt.NDArray[np.bool_]) -> SupportCheck:
        inside[0] = True
        try:
            found = original_check(basis, mask)
        finally:
            inside[0] = False
        checks.append(found)
        return found

    def eliminate(rows: Iterable[list[int]]) -> tuple[dict[int, cb.Row], int]:
        if inside[0]:
            work.append("eliminate")
        return original_eliminate(rows)

    def operational_rows(
        mapped: tuple[npt.NDArray[np.intp], ...],
        count: int,
        budget: int | None,
        **options: Any,
    ) -> object:
        if inside[0]:
            work.append(f"first block of {count} levels")
        return original_rows(mapped, count, budget, **options)

    monkeypatch.setattr(cb, "_positive_support", check)
    monkeypatch.setattr(cb, "eliminate", eliminate)
    monkeypatch.setattr(cb, "_operational_rows", operational_rows)
    fit = pm.fit(formula, data.frame, omega=1.0, tau=2.5, cluster="pair", certification="full")
    assert fit.provenance.certified
    partial = sum(c.eliminated for c in checks)
    assert partial  # a partial support was checked
    # Pair first: the existing loop on the pair block, once per partial mask.  Pair
    # last: the anchors on the pair block; neither the loop on the small first block
    # nor the full elimination comes back.
    if order == "pair_first":
        assert work == [work[0]] * partial
        assert work[0] == "first block of 400 levels"
    else:
        assert work == []
    for found, expected in zip(_arrays(fit), _arrays(reference), strict=True):
        np.testing.assert_array_equal(found, expected)
