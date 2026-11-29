"""Regression tests for the exact retained action on cancelled-quotient tails."""

import numpy as np
import pytest

from powermean.fe.admission_incidence import quotient_rank
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import cancel_structure
from powermean.fe.cancelled_joint_basis import _basis_from_cancelled_quotient
from powermean.fe.certificate_basis import _witness_proof, CertificateBasis
from powermean.fe.certificate_coordinates import coordinates, retained_coordinates
from powermean.fe.groups import Grouping, encode_block
from powermean.fe.reductions import immutable_array


@pytest.fixture
def mixed_basis():
    pair = np.repeat(np.arange(7), 4)
    a = np.tile([0, 1, 0, 1], 7)
    b = np.tile([0, 0, 1, 1], 7)
    structure = cancel_structure(pair, (a, b))
    grouping = Grouping(
        (encode_block(pair, name="pair"), encode_block(a, name="a"), encode_block(b, name="b")),
        np.arange(pair.size),
    )
    basis = _basis_from_cancelled_quotient(
        grouping, structure, quotient_rank(structure, WorkLog())
    )
    assert basis is not None
    proof = _witness_proof(basis)
    assert proof is not None
    context = proof.blocks[0].context
    assert context is not None and context.factors is not None
    row = next(
        i for i, tail in enumerate(context.factors.tails)
        if tail.positions and not tail.denominators
    )
    effects = tuple(
        immutable_array(np.arange(1, block.n_levels + 1, dtype=np.float64))
        for block in grouping.blocks
    )
    return basis, proof, context, row, structure.n_groups, effects


@pytest.mark.parametrize("scale", [2.0**-450, 1.0, 2.0**450])
def test_retained_action_accepts_implicit_integer_denominators(mixed_basis, scale):
    basis, _, _, _, heads, effects = mixed_basis
    effects = tuple(immutable_array(effect * scale) for effect in effects)
    expected = coordinates(basis, effects)[heads:]
    retained = retained_coordinates(basis, effects)
    assert retained is not None
    np.testing.assert_array_equal(retained, expected)
    with np.errstate(under="raise"):
        assert retained_coordinates(basis, effects) is None


@pytest.mark.parametrize("denominator", [1, 3, 0, -1, "surplus"])
def test_retained_action_checks_explicit_denominators(mixed_basis, denominator):
    basis, proof, context, row, heads, effects = mixed_basis
    tails = list(context.factors.tails)
    width = len(tails[row].positions)
    found = (1,) * (width + 1) if denominator == "surplus" else (denominator,) * width
    tails[row] = tails[row]._replace(denominators=found)
    revised = context._replace(factors=context.factors._replace(tails=tuple(tails)))
    altered = proof._replace(blocks=tuple(block._replace(context=revised) for block in proof.blocks))
    changed = CertificateBasis(**(vars(basis) | {"witnesses": altered, "echelon": altered}))
    retained = retained_coordinates(changed, effects)
    if denominator in (1, 3):
        assert retained is not None
        np.testing.assert_array_equal(retained, coordinates(changed, effects)[heads:])
    else:
        assert retained is None
