"""The checked group reductions agree with the optional matrix kernel."""

from __future__ import annotations

import numpy as np
import pytest

from powermean.fe import reductions

N_GROUPS = 72
N_ROWS = 1201
N_COLUMNS = 7


@pytest.mark.parametrize("logarithmic", [False, True])
def test_matrix_group_sums_keep_numpy_arithmetic(
    logarithmic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = reductions._native_group_sum_rows()
    if kernel is None:
        pytest.skip("native matrix group reduction is unavailable")
    rng = np.random.default_rng(77)
    values = rng.standard_normal((N_ROWS, N_COLUMNS))
    values[::4] *= 1e-12
    values[1::6] = -np.inf if logarithmic else -0.0
    codes = rng.integers(N_GROUPS - 3, size=N_ROWS, dtype=np.int64)
    reduce = reductions.group_logsumexp if logarithmic else reductions.group_sum
    calls = []

    def checked(*args):
        calls.append(args[0].shape)
        return kernel(*args)

    with monkeypatch.context() as controls:
        controls.setattr(reductions, "_native_group_sum_rows", lambda: checked)
        found = reduce(values, codes, N_GROUPS)
    monkeypatch.setattr(reductions, "_native_group_sum_rows", lambda: None)
    fallback = reduce(values, codes, N_GROUPS)
    assert calls == [values.shape]
    assert found.tobytes() == fallback.tobytes()
    assert not found.flags.writeable


def test_matrix_group_sum_replays_the_overflow_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if reductions._native_group_sum_rows() is None:
        pytest.skip("native matrix group reduction is unavailable")
    values = np.full((N_ROWS, N_COLUMNS), 1.5e308)
    codes = np.zeros(N_ROWS, dtype=np.int64)
    with pytest.raises(FloatingPointError, match="overflow") as native:
        reductions.group_sum(values, codes, 1)
    monkeypatch.setattr(reductions, "_native_group_sum_rows", lambda: None)
    with pytest.raises(FloatingPointError, match="overflow") as fallback:
        reductions.group_sum(values, codes, 1)
    assert str(native.value) == str(fallback.value)
