"""Contracts for the energy core.

S1  Energy descent: one modern-Hopfield update never increases the energy,
    ``hopfield_energy(hopfield_update(xi, X, beta), X, beta) <= hopfield_energy(xi, X, beta) + tol``
    for random l2-normalized patterns ``X`` and query ``xi`` at any ``beta > 0``. This is the
    CCCP guarantee (Ramsauer et al., 2020) that makes the store an associative memory; the
    update output is a convex combination of unit patterns, so it leaves the unit sphere and
    the energy is read at that raw point (the ``1/2||xi||^2`` term keeps E defined off-sphere).
"""

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from bam.energy_core import hopfield_energy, hopfield_update

# A single descent step is exact in theory; the floor absorbs only float-point noise, and is
# far below the O(1)+ violation a flipped energy sign or a broken update would produce.
DESCENT_TOL = 1e-6


@st.composite
def patterns_and_query(draw):
    """Draw (xi, X, beta): X is d x N with l2-normalized columns, xi is an l2-normalized
    d-vector, beta > 0. Degenerate (near-zero) columns or query are rejected before
    normalizing so no direction is undefined."""
    d = draw(st.integers(min_value=2, max_value=16))
    n = draw(st.integers(min_value=1, max_value=12))
    beta = draw(st.floats(min_value=0.1, max_value=30.0))
    elems = st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False)
    X = draw(hnp.arrays(dtype=np.float64, shape=(d, n), elements=elems))
    xi = draw(hnp.arrays(dtype=np.float64, shape=d, elements=elems))
    assume(np.all(np.linalg.norm(X, axis=0) > 1e-6))
    assume(np.linalg.norm(xi) > 1e-6)
    X = X / np.linalg.norm(X, axis=0, keepdims=True)
    xi = xi / np.linalg.norm(xi)
    return xi, X, beta


@settings(deadline=None, max_examples=300)
@given(patterns_and_query())
def test_s1_energy_non_increasing_under_update(case):
    xi, X, beta = case
    before = hopfield_energy(xi, X, beta)
    after = hopfield_energy(hopfield_update(xi, X, beta), X, beta)
    assert after <= before + DESCENT_TOL


def test_s1_query_at_a_stored_pattern_is_near_a_fixed_point():
    """A query sitting on a well-separated stored pattern is already (near) an energy minimum:
    the update barely moves and the energy does not rise. Anchors the property test with a
    concrete, inspectable case."""
    X = np.eye(6)  # six orthonormal stored patterns as columns
    xi = X[:, 0].copy()
    before = hopfield_energy(xi, X, beta=8.0)
    after = hopfield_energy(hopfield_update(xi, X, beta=8.0), X, beta=8.0)
    assert after <= before + DESCENT_TOL
