"""Immutable buffer reuse keeps detached metadata and mutable-input isolation."""

import numpy as np
import pytest

from powermean.fe.reductions import immutable_array
from powermean.model.rows import _immutable


@pytest.mark.parametrize("shape", [(12,), (4, 3), (2, 2, 3)])
@pytest.mark.filterwarnings(
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning"
)
def test_package_owned_shaped_buffers_are_reused_with_detached_metadata(shape):
    original = np.arange(12, dtype=np.float64).reshape(shape)
    source = _immutable(original)
    result = immutable_array(source)
    assert result is not source
    assert np.shares_memory(result, source)
    assert result.tobytes() == original.tobytes()
    source.shape = (12,)
    source.base.shape = (2, 6)
    assert result.shape == shape
    with pytest.raises(ValueError, match="WRITEABLE"):
        result.setflags(write=True)
    with pytest.raises(ValueError, match="WRITEABLE"):
        source.base.setflags(write=True)
    original[:] = -1
    assert result.tobytes() == np.arange(12, dtype=np.float64).tobytes()


def test_root_bytes_reuse_preserves_original_float_bits():
    bits = np.array(
        [0, 1 << 63, 1, 0x7FF8000000000123, 0x7FF0000000000000], dtype=np.uint64
    )
    owner = bits.tobytes()
    source = np.frombuffer(owner, dtype=np.uint8).view(np.float64)
    result = immutable_array(source)
    assert np.shares_memory(source, result)
    assert result.dtype == np.float64
    assert result.tobytes() == owner


@pytest.mark.parametrize("kind", ["partial", "strided", "mutable", "memoryview"])
def test_uncertain_or_partial_owners_keep_the_copy_path(kind):
    original = np.arange(24, dtype=np.float64).reshape(6, 4)
    if kind == "partial":
        source = _immutable(original)[1:]
    elif kind == "strided":
        source = _immutable(original)[:, ::2]
    elif kind == "mutable":
        source = original.view()
        source.setflags(write=False)
    else:
        payload = bytearray(original.tobytes())
        source = np.frombuffer(memoryview(payload).toreadonly(), dtype=np.float64)
    before = source.tobytes()
    result = immutable_array(source)
    assert not np.shares_memory(result, source)
    assert result.tobytes() == before
    assert result.shape == source.shape
    assert not result.flags.writeable
    original[:] = -1
    if kind == "memoryview":
        payload[:] = bytes(len(payload))
    assert result.tobytes() == before


def test_readonly_array_subclass_is_copied():
    class ArraySubclass(np.ndarray):
        pass

    source = _immutable(np.arange(12, dtype=np.float64)).view(ArraySubclass)
    result = immutable_array(source)
    assert type(result) is np.ndarray
    assert not np.shares_memory(result, source)
    assert result.tobytes() == source.tobytes()


@pytest.mark.parametrize("shape", [(0,), (0, 3), ()])
def test_empty_and_scalar_metadata_remain_detached(shape):
    source = _immutable(np.zeros(shape))
    result = immutable_array(source)
    assert result is not source
    assert result.shape == shape
    assert result.tobytes() == source.tobytes()
    with pytest.raises(ValueError, match="WRITEABLE"):
        result.setflags(write=True)


def test_failed_optional_view_allocation_uses_the_existing_copy(monkeypatch):
    source = _immutable(np.arange(12, dtype=np.float64).reshape(4, 3))
    original = np.frombuffer
    failed = False

    def once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise MemoryError("optional detached view")
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "frombuffer", once)
    result = immutable_array(source)
    assert failed
    assert not np.shares_memory(result, source)
    assert result.tobytes() == source.tobytes()
    assert not result.flags.writeable
