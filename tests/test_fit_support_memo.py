"""A fit's exact positive-support checks are kept for the fit (PERFA item 2).

Codex 19#issuecomment-7226807506: on one basis, masks selecting rows (0, 1, 2) and
(0, 1, 3) both have three positive rows but support ranks 3 and 2; the memo key is
the exact aligned mask, never a count.

Issue #65 (PERFB item 5): NumPy lets a holder reassign the dtype, shape or strides
of a frozen array in place; ``basis.selected.dtype = np.int8`` turns ``n_kept`` from 3
into 24 while the memo returned the old answer.  The memo now fails closed on that
metadata, and it keeps at most ``SUPPORT_MASKS`` masks per basis.
"""

import warnings
from collections.abc import Callable
from dataclasses import replace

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
    support_memo,
)
from powermean.fe.groups import encode_blocks
from powermean.testing import threeway_data


def _pairs_basis() -> CertificateBasis:
    # The reviewer's four ordered pairs (u0, f0), (u0, f1), (u1, f0), (u0, f0).
    grouping = encode_blocks(
        {"u": ["u0", "u0", "u1", "u0"], "f": ["f0", "f1", "f0", "f0"]},
        positions=[3, 5, 7, 9],
    )
    return certificate_basis(grouping)


def _rows(*selected: int) -> npt.NDArray[np.bool_]:
    mask = np.zeros(4, dtype=bool)
    mask[list(selected)] = True
    return mask


def _counted(monkeypatch: pytest.MonkeyPatch) -> list[npt.NDArray[np.bool_]]:
    calls: list[npt.NDArray[np.bool_]] = []
    original = cb._positive_support

    def spy(basis: CertificateBasis, mask: npt.NDArray[np.bool_]) -> SupportCheck:
        calls.append(mask.copy())
        return original(basis, mask)

    monkeypatch.setattr(cb, "_positive_support", spy)
    return calls


def test_masks_with_equal_counts_keep_their_own_support_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis = _pairs_basis()
    first, second = _rows(0, 1, 2), _rows(0, 1, 3)
    plain = (positive_support(basis, first), positive_support(basis, second))
    assert (plain[0].rows, plain[1].rows) == (3, 3)
    assert (plain[0].rank, plain[1].rank) == (3, 2)
    calls = _counted(monkeypatch)
    with support_memo():
        found = [positive_support(basis, m) for m in (first, second, first, second)]
    assert [f.rank for f in found] == [3, 2, 3, 2]
    assert found == [plain[0], plain[1], plain[0], plain[1]]
    assert len(calls) == 2
    assert found[2] is found[0]
    assert found[3] is found[1]


def test_a_mask_changed_in_place_is_checked_afresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis = _pairs_basis()
    mask = _rows(0, 1, 2)
    calls = _counted(monkeypatch)
    with support_memo():
        assert positive_support(basis, mask).rank == 3
        mask[2], mask[3] = False, True
        assert positive_support(basis, mask).rank == 2
    assert len(calls) == 2


def test_no_reuse_outside_the_scope_or_across_bases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis, other = _pairs_basis(), _pairs_basis()
    mask = _rows(0, 1, 2)
    calls = _counted(monkeypatch)
    positive_support(basis, mask)
    positive_support(basis, mask)
    with support_memo():
        positive_support(basis, mask)
        positive_support(other, mask)
    positive_support(basis, mask)
    assert len(calls) == 5


def test_a_basis_with_writeable_arrays_is_never_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis = _pairs_basis()
    writable = replace(
        basis, positions=tuple(np.array(p, copy=True) for p in basis.positions)
    )
    assert all(p.flags.writeable for p in writable.positions)
    mask = _rows(0, 1, 2)
    calls = _counted(monkeypatch)
    with support_memo():
        assert positive_support(writable, mask) == positive_support(writable, mask)
    assert len(calls) == 2


def test_a_swapped_field_is_checked_afresh(monkeypatch: pytest.MonkeyPatch) -> None:
    basis = _pairs_basis()
    mask = _rows(0, 1, 2)
    calls = _counted(monkeypatch)
    with support_memo():
        positive_support(basis, mask)
        object.__setattr__(basis, "selected", cb._owned(basis.selected.tobytes()))
        positive_support(basis, mask)
    assert len(calls) == 2


def test_a_zero_heavy_gamma_fit_checks_each_support_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # PERF item 4: twelve checks of one (basis, mask) key in a zero-heavy Gamma fit.
    data = threeway_data("wz2", countries=12, years=4, zeros=0.3)
    reference = pm.fit(
        data.formula,
        data.frame,
        certification="full",
        omega=1.0,
        tau=2.0,
        cluster="pair",
    )
    seen: list[tuple[int, bytes]] = []
    original_public = cb.positive_support

    def spy_public(
        basis: CertificateBasis, positive: npt.NDArray[np.bool_]
    ) -> SupportCheck:
        seen.append((id(basis), np.asarray(positive).tobytes()))
        return original_public(basis, positive)

    for module in (
        "powermean.solve.reduced_execution",
        "powermean.solve.absorbed_certificate",
    ):
        monkeypatch.setattr(f"{module}.positive_support", spy_public)
    calls = _counted(monkeypatch)
    fit = pm.fit(
        data.formula,
        data.frame,
        certification="full",
        omega=1.0,
        tau=2.0,
        cluster="pair",
    )
    assert fit.provenance.certified
    assert len(seen) > len(set(seen))
    assert len(calls) == len(set(seen))
    for name in ("coef", "vcov", "predict"):
        found = np.ascontiguousarray(getattr(fit, name)().to_numpy())
        expected = np.ascontiguousarray(getattr(reference, name)().to_numpy())
        np.testing.assert_array_equal(found.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("bad", [np.ones(3, dtype=bool), np.ones(4)])
def test_the_mask_check_is_unchanged_inside_the_scope(
    bad: npt.NDArray[np.bool_],
) -> None:
    with support_memo(), pytest.raises(ValueError, match="one boolean per row"):
        positive_support(_pairs_basis(), bad)


def _reassigned(array: npt.NDArray[np.generic], field: str) -> Callable[[], None]:
    """Reassign one metadata field of ``array`` in place, as the #65 probe does."""

    def change() -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            if field == "dtype":
                setattr(array, "dtype", np.dtype(np.int8))  # noqa: B010
            elif field == "shape":
                setattr(array, "shape", (array.size, 1))  # noqa: B010
            else:
                setattr(array, "strides", (0,))  # noqa: B010

    return change


def test_a_reassigned_dtype_is_checked_afresh(monkeypatch: pytest.MonkeyPatch) -> None:
    # The reviewer's probe on #65: n_kept 3 -> 24 after the dtype of `selected` moves.
    basis = _pairs_basis()
    mask = _rows(0, 1, 2)
    full = np.ones(4, dtype=bool)
    with support_memo():
        assert positive_support(basis, mask).kept == 3
        assert positive_support(basis, full).kept == 3
        calls = _counted(monkeypatch)
        _reassigned(basis.selected, "dtype")()
        assert basis.n_kept == 24
        assert positive_support(basis, mask).kept == 24
        assert positive_support(basis, full).kept == 24
    assert len(calls) == 2
    assert positive_support(basis, full).kept == 24


@pytest.mark.parametrize("field", ["dtype", "shape", "strides"])
@pytest.mark.parametrize("which", ["selected", "positions", "codes", "grouping"])
def test_any_reassigned_layout_is_checked_afresh(
    monkeypatch: pytest.MonkeyPatch, field: str, which: str
) -> None:
    basis = _pairs_basis()
    target = {
        "selected": basis.selected,
        "positions": basis.positions[1],
        "codes": basis.grouping.blocks[1].codes,
        "grouping": basis.grouping.positions,
    }[which]
    if field == "strides" and target.size < 2:
        pytest.skip("a one-element array has no other strides")
    mask = _rows(0, 1, 2)
    calls = _counted(monkeypatch)
    with support_memo():
        positive_support(basis, mask)
        positive_support(basis, mask)
        assert len(calls) == 1
        _reassigned(target, field)()
        try:
            positive_support(basis, mask)
        except (IndexError, TypeError, ValueError):
            # A refusal of the changed arrays (here or by the row check before the
            # memo) is a fresh reading too, never the stored answer.
            assert len(calls) in (1, 2)
        else:
            assert len(calls) == 2


def test_the_masks_kept_per_basis_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    grouping = encode_blocks(
        {"u": [f"u{i % 5}" for i in range(20)], "f": [f"f{i % 4}" for i in range(20)]}
    )
    basis = certificate_basis(grouping)
    masks = []
    for i in range(cb.SUPPORT_MASKS + 3):
        mask = np.ones(20, dtype=bool)
        mask[i] = False
        masks.append(mask)
    plain = [positive_support(basis, m) for m in masks]
    calls = _counted(monkeypatch)
    with support_memo():
        found = [positive_support(basis, m) for m in masks]
        stored = cb._SUPPORT_MEMO.get()
        assert stored is not None
        assert len(stored[id(basis)][3]) == cb.SUPPORT_MASKS
        # The newest masks are kept; the oldest is checked again.
        again = [positive_support(basis, m) for m in masks[-cb.SUPPORT_MASKS :]]
        assert len(calls) == len(masks)
        positive_support(basis, masks[0])
        assert len(calls) == len(masks) + 1
    assert found == plain
    assert again == plain[-cb.SUPPORT_MASKS :]


def test_zero_heavy_gamma_requested_inference_matches_full():
    data = threeway_data("wz2", countries=12, years=4, zeros=0.3)
    options = {"omega": 1.0, "tau": 2.0, "cluster": "pair"}
    native = pm.fit(data.formula, data.frame, **options)
    full = pm.fit(data.formula, data.frame, certification="full", **options)
    assert native.success
    assert native.certificate is None
    assert full.provenance.certified
    np.testing.assert_array_equal(native.sample.positions, full.sample.positions)
    for name in ("coef", "vcov", "se"):
        np.testing.assert_allclose(
            getattr(native, name)(), getattr(full, name)(), atol=1e-7, rtol=0
        )
