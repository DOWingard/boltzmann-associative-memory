"""Contracts for the stateful store.

S2  Exact recall: with well-separated patterns at high beta, querying a stored pattern
    returns it first, with top1 ~ 1, low norm_entropy, and ambiguous=False.
S4  No fork: read(q).confidence is exactly what confidence_gate.retrieval_confidence returns
    for the same scores at the store's own beta/tau — the store passes through, never reforks.
S5  Boundary contracts (review decision 0.6): empty-store read/energy raise a BAM-level
    ValueError whose message is BAM's (no gate-internal leak); a wrong-length vector raises;
    a zero vector under normalize raises; k > N is clamped, not an error.
"""

import numpy as np
import pytest

from confidence_gate import retrieval_confidence

from bam.memory import BoltzmannMemory


def _orthonormal_patterns(d, n, seed):
    """n mutually orthogonal unit patterns as rows (n x d) — the cleanest well-separated set."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, n)))
    return q.T  # columns of q are orthonormal -> rows of q.T are the patterns


# ---- S2 ---------------------------------------------------------------------

def test_s2_exact_recall_of_a_stored_pattern():
    patterns = _orthonormal_patterns(d=64, n=8, seed=0)
    mem = BoltzmannMemory(dim=64, beta=8.0)
    for i, p in enumerate(patterns):
        mem.write(p, f"fact-{i}")

    target = 3
    res = mem.read(patterns[target], k=5)

    assert res.items[0] == "fact-3"
    assert res.confidence.top1 > 0.9
    assert res.confidence.norm_entropy < 0.1
    assert res.confidence.ambiguous is False


# ---- S4 ---------------------------------------------------------------------

def test_s4_store_does_not_fork_the_gate():
    rng = np.random.default_rng(1)
    raw_patterns = rng.normal(size=(12, 32))
    q_raw = rng.normal(size=32)

    # Non-default beta/tau: a read that re-forked the gate with defaults would diverge here.
    mem = BoltzmannMemory(dim=32, beta=6.0, tau_entropy=0.4, tau_top1=0.55)
    for i, p in enumerate(raw_patterns):
        mem.write(p, i)
    res = mem.read(q_raw, k=12)

    # Reconstruct the exact scores the store builds: l2-normalize each pattern and the query
    # the same way, then call the gate directly with the store's own beta/tau.
    xn = raw_patterns / np.linalg.norm(raw_patterns, axis=1, keepdims=True)
    qn = q_raw / np.linalg.norm(q_raw)
    expected = retrieval_confidence(xn @ qn, beta=6.0, tau_entropy=0.4, tau_top1=0.55)

    assert np.allclose(res.confidence.p, expected.p, rtol=1e-9, atol=1e-12)
    assert res.confidence.top1 == pytest.approx(expected.top1, rel=1e-9)
    assert res.confidence.norm_entropy == pytest.approx(expected.norm_entropy, rel=1e-9)
    assert res.confidence.ambiguous == expected.ambiguous


# ---- S5 ---------------------------------------------------------------------

def test_s5_empty_store_read_raises_bam_error_not_gate_leak():
    mem = BoltzmannMemory(dim=4)
    # "empty store" is BAM's wording; the gate's leaked message ("distribution over zero
    # candidates") would not match, so removing the guard fails this test.
    with pytest.raises(ValueError, match="empty store"):
        mem.read(np.ones(4))


def test_s5_empty_store_energy_raises_bam_error():
    mem = BoltzmannMemory(dim=4)
    with pytest.raises(ValueError, match="empty store"):
        mem.energy(np.ones(4))


def test_s5_wrong_length_vector_raises():
    mem = BoltzmannMemory(dim=4)
    with pytest.raises(ValueError, match="shape"):
        mem.write(np.ones(3), "x")


def test_s5_zero_vector_with_normalize_raises():
    mem = BoltzmannMemory(dim=4, normalize=True)
    with pytest.raises(ValueError, match="zero vector"):
        mem.write(np.zeros(4), "x")


def test_s5_zero_vector_without_normalize_is_allowed():
    mem = BoltzmannMemory(dim=4, normalize=False)
    assert mem.write(np.zeros(4), "x") == "mem-0"


def test_s5_k_greater_than_n_is_clamped():
    patterns = _orthonormal_patterns(d=8, n=3, seed=2)
    mem = BoltzmannMemory(dim=8, beta=8.0)
    for i, p in enumerate(patterns):
        mem.write(p, i)

    res = mem.read(patterns[0], k=10)  # k=10 > N=3
    assert len(res.items) == 3
