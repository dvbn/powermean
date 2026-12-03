"""A fit validates each held basis construction once (PERFA item 1).

Codex 19#issuecomment-7226807506: grouping records that differ only in their
original-row positions, (3, 5, 7, 9) against (4, 6, 8, 10), or only in their block
names, share a codes-only digest; the complete content distinguishes them and a
held basis is refused against the changed grouping.  A memo may find a candidate;
the validated proof is bound to its own grouping.
"""

import contextlib
from dataclasses import fields, replace

import numpy as np
import pytest

import powermean as pm
from powermean.fe import certificate_basis as cb
from powermean.fe.certificate_basis import (
    certificate_basis,
    hold_prepared,
    owned_basis,
    validation_memo,
)
from powermean.fe.groups import encode_blocks
from powermean.interface import fe_dispatch
from powermean.testing import threeway_data


class _Owner:
    """A plain owner of a grouping (owned_basis reads ``grouping`` and its dict)."""

    def __init__(self, grouping):
        self.grouping = grouping


def _grouping(positions=(3, 5, 7, 9), names=("u", "f")):
    # The reviewer's four ordered pairs (u0, f0), (u0, f1), (u1, f0), (u0, f0).
    labels = (["u0", "u0", "u1", "u0"], ["f0", "f1", "f0", "f0"])
    return encode_blocks(dict(zip(names, labels, strict=True)), positions=positions)


def _counted(monkeypatch):
    calls = []
    original = cb._valid

    def spy(held, grouping, content):
        calls.append(grouping)
        return original(held, grouping, content)

    monkeypatch.setattr(cb, "_valid", spy)
    return calls


def _same(found, expected):
    for field in fields(cb.CertificateBasis):
        if field.name == "grouping":
            assert found.grouping is not None
            continue
        a, b = getattr(found, field.name), getattr(expected, field.name)
        if field.name == "rank":
            assert cb._rank_values(a) == cb._rank_values(b)
        elif isinstance(a, np.ndarray):
            assert np.array_equal(a, b)
            assert a.dtype == b.dtype
        elif isinstance(a, tuple) and a and isinstance(a[0], np.ndarray):
            assert len(a) == len(b)
            assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
        else:
            assert cb._same_structure(a, b)


def test_one_validation_per_held_construction_in_a_fit(monkeypatch):
    owner = _Owner(_grouping())
    first = owned_basis(owner)
    calls = _counted(monkeypatch)
    owned_basis(owner)
    owned_basis(owner)
    assert len(calls) == 2  # every read validates outside a fit
    calls.clear()
    with validation_memo():
        found = [owned_basis(owner) for _ in range(4)]
    assert len(calls) == 1
    for basis in found:
        _same(basis, first)
        assert basis.grouping is owner.grouping


@pytest.mark.parametrize(
    "changed",
    [{"positions": (4, 6, 8, 10)}, {"names": ("x", "y")}],
    ids=["positions", "names"],
)
def test_an_equal_codes_grouping_is_never_offered_the_other_proof(monkeypatch, changed):
    owner = _Owner(_grouping())
    other = _Owner(_grouping(**changed))
    assert cb._content(owner.grouping) != cb._content(other.grouping)
    with validation_memo():
        owned_basis(owner)
        calls = _counted(monkeypatch)
        offered = []
        original_replace = cb._Held._replace

        def spy_replace(self, **kwargs):
            offered.append(kwargs)
            return original_replace(self, **kwargs)

        monkeypatch.setattr(cb._Held, "_replace", spy_replace)
        found = owned_basis(other)
    assert not offered  # no candidate: the complete content differs
    assert all(g is other.grouping for g in calls)
    _same(found, certificate_basis(other.grouping))
    # The first grouping's held values are refused against the changed grouping.
    held = vars(owner)[cb.HELD]
    assert not cb._valid(
        held._replace(grouping=id(other.grouping)),
        other.grouping,
        cb._content(other.grouping),
    )


def test_an_equal_content_grouping_validates_the_candidate_against_itself(
    monkeypatch,
):
    owner, twin = _Owner(_grouping()), _Owner(_grouping())
    assert owner.grouping is not twin.grouping
    assert cb._content(owner.grouping) == cb._content(twin.grouping)
    with validation_memo():
        owned_basis(owner)
        calls = _counted(monkeypatch)
        found = owned_basis(twin)
        again = owned_basis(twin)
    assert calls == [twin.grouping]  # one full validation, on its own grouping
    assert vars(twin)[cb.HELD].grouping == id(twin.grouping)
    for basis in (found, again):
        assert basis.grouping is twin.grouping
        _same(basis, certificate_basis(twin.grouping))


def test_a_changed_grouping_is_validated_afresh_and_refused(monkeypatch):
    owner = _Owner(_grouping())
    with validation_memo():
        owned_basis(owner)
        changed = _grouping(positions=(4, 6, 8, 10))
        object.__setattr__(owner.grouping, "positions", changed.positions)
        calls = _counted(monkeypatch)
        found = owned_basis(owner)
    assert calls  # the held values were validated on the new content and refused
    _same(found, certificate_basis(owner.grouping))
    assert vars(owner)[cb.HELD].content == cb._content(owner.grouping)


def test_hold_prepared_holds_only_a_validated_basis_inside_a_fit():
    grouping = _grouping()
    basis = certificate_basis(grouping)
    sample = object.__new__(cb.FESample)
    object.__setattr__(sample, "grouping", grouping)
    hold_prepared(sample, basis)
    assert cb.HELD not in vars(sample)  # outside a fit: nothing
    with validation_memo():
        hold_prepared(sample, certificate_basis(_grouping()))  # another grouping
        assert cb.HELD not in vars(sample)
        forged = replace(basis, selected=cb._owned(basis.selected[:-1].tobytes()))
        hold_prepared(sample, forged)  # not the canonical construction
        assert cb.HELD not in vars(sample)
        hold_prepared(sample, basis)
        held = vars(sample)[cb.HELD]
        hold_prepared(sample, basis)  # an existing construction is kept
        assert vars(sample)[cb.HELD] is held
    assert cb._valid(held, grouping, cb._content(grouping))


def _arrays(fit):
    found = [fit.coef(), fit.vcov(), fit.se(), fit.predict(), *fit.fixef().values()]
    return [np.ascontiguousarray(v.to_numpy()).view(np.uint64) for v in found]


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize(("omega", "tau"), [(0.5, 2.1), (1.0, 0.85), (1.0, 2.5)])
@pytest.mark.parametrize("order", ["pair_first", "pair_last"])
def test_a_root_fit_builds_one_basis_and_reports_the_same_bits(
    monkeypatch, omega, tau, order
):
    # Advisor 19#issuecomment-7227696559: the basis route depends on the order of
    # the FE terms; both orders must report the base route's bits.
    data = threeway_data("wz2", countries=20, years=5)
    formula = data.formula
    if order == "pair_last":
        slopes, terms = formula.split("|")
        first, *rest = (t.strip() for t in terms.split("+"))
        formula = f"{slopes}| {' + '.join([*rest, first])}"
    with pytest.MonkeyPatch.context() as patch:
        # The base route: no memo, no held prepared basis.
        patch.setattr(fe_dispatch, "validation_memo", contextlib.nullcontext)
        patch.setattr(fe_dispatch, "hold_prepared", lambda *_a: None)
        reference = pm.fit(formula, data.frame, omega=omega, tau=tau, cluster="pair")
    proposals = []
    original = cb._proposal
    monkeypatch.setattr(cb, "_proposal", lambda g: proposals.append(g) or original(g))
    calls = _counted(monkeypatch)
    fit = pm.fit(formula, data.frame, omega=omega, tau=tau, cluster="pair")
    assert fit.success
    assert (fit.provenance.status, fit.provenance.level) == (
        reference.provenance.status,
        reference.provenance.level,
    )
    assert not proposals
    assert len(calls) <= 2  # the held basis, and one twin grouping's candidate
    for found, expected in zip(_arrays(fit), _arrays(reference), strict=True):
        np.testing.assert_array_equal(found, expected)
