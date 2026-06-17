"""End-to-end integration test: every public capability in one realistic scenario.

A coding agent's long-term operational memory holds four near-duplicate "<X> key rotated
Tuesday" facts (the overlapping-memory failure mode) plus three well-separated facts. These
tests drive the full surface — construction and imported defaults, write/read/energy/len,
crisp vs. blended recall, the energy core (descent, completion, blend), normalize=False, k>N
clamping, and the boundary errors — and assert the store reproduces the gate's verdict
exactly and the energy core descends on the real stored patterns.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from confidence_gate import (
    DEFAULT_BETA,
    DEFAULT_TAU_ENTROPY,
    DEFAULT_TAU_TOP1,
    Confidence,
    retrieval_confidence,
)

from bam import BoltzmannMemory, hopfield_energy, hopfield_update

DIM = 128
KEY_FACTS = ("deploy", "api", "signing", "ssh")  # near-duplicate "<X> key rotated Tuesday"
DISTINCT_FACTS = ("staging-db", "ci-runners", "oncall")
ORDER = KEY_FACTS + DISTINCT_FACTS


def _unit(v):
    return v / np.linalg.norm(v)


def _at_cosine(target, cos, seed):
    """A unit vector at exactly cosine ``cos`` to unit ``target`` (orthogonal noise from seed)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=target.size)
    e = _unit(e - (e @ target) * target)
    return cos * target + np.sqrt(1.0 - cos**2) * e


@pytest.fixture
def scenario():
    """A populated 7-fact store: four near-duplicate key-rotation facts + three distinct."""
    rng = np.random.default_rng(42)
    topic = _unit(rng.normal(size=DIM))
    key_facts = {n: _unit(topic + 0.04 * rng.normal(size=DIM)) for n in KEY_FACTS}
    distinct = {n: _unit(rng.normal(size=DIM)) for n in DISTINCT_FACTS}
    vecs = {**key_facts, **distinct}
    mem = BoltzmannMemory(dim=DIM)
    ids = [mem.write(vecs[n], {"id": n}) for n in ORDER]
    X = np.stack([vecs[n] for n in ORDER], axis=1)  # d x N, unit columns
    return SimpleNamespace(
        mem=mem, vecs=vecs, key_facts=key_facts, distinct=distinct, ids=ids, X=X
    )


def test_e2e_defaults_imported_from_gate():
    mem = BoltzmannMemory(dim=DIM)
    assert mem.beta == DEFAULT_BETA
    assert mem.tau_entropy == DEFAULT_TAU_ENTROPY
    assert mem.tau_top1 == DEFAULT_TAU_TOP1
    assert len(mem) == 0


def test_e2e_write_assigns_ids_and_tracks_length(scenario):
    assert scenario.ids == [f"mem-{i}" for i in range(len(ORDER))]
    assert len(scenario.mem) == len(ORDER)


def test_e2e_crisp_recall_is_unambiguous(scenario):
    query = _at_cosine(scenario.distinct["staging-db"], 0.8, seed=7)
    res = scenario.mem.read(query, k=3)
    assert res.items[0]["id"] == "staging-db"
    assert res.confidence.ambiguous is False
    assert res.confidence.top1 > 0.9
    assert res.confidence.norm_entropy < 0.1
    assert len(res.items) == 3


def test_e2e_multiplicity_recall_is_flagged(scenario):
    query = _unit(sum(scenario.key_facts.values()))  # centroid of the near-duplicate cluster
    res = scenario.mem.read(query, k=4)
    assert res.confidence.ambiguous is True
    assert res.confidence.top1 < 0.5
    assert res.confidence.norm_entropy > 0.5
    assert {it["id"] for it in res.items} == set(KEY_FACTS)


def test_e2e_read_does_not_fork_the_gate(scenario):
    query = _unit(sum(scenario.key_facts.values()))
    res = scenario.mem.read(query, k=4)
    expected = retrieval_confidence(
        scenario.X.T @ query, scenario.mem.beta, scenario.mem.tau_entropy, scenario.mem.tau_top1
    )
    assert isinstance(res.confidence, Confidence)
    assert np.allclose(res.confidence.p, expected.p)
    assert res.confidence.ambiguous == expected.ambiguous
    assert np.isclose(res.confidence.top1, expected.top1)
    assert np.isclose(res.energy, hopfield_energy(query, scenario.X, scenario.mem.beta))
    ranked = [ORDER[j] for j in np.argsort(-res.confidence.p)[:4]]
    assert [it["id"] for it in res.items] == ranked


def test_e2e_energy_is_finite_and_not_the_ambiguity_signal(scenario):
    # Energy is descriptive context, not the trust signal: a deep near-duplicate basin can sit
    # at LOWER energy than a crisp recall, so the gate's flag — never the energy — gates trust.
    crisp = _at_cosine(scenario.distinct["staging-db"], 0.8, seed=7)
    blended = _unit(sum(scenario.key_facts.values()))
    assert np.isfinite(scenario.mem.energy(crisp))
    assert np.isfinite(scenario.mem.energy(blended))


def test_e2e_energy_descends_on_real_store(scenario):
    for seed in range(15):
        query = _unit(np.random.default_rng(100 + seed).normal(size=DIM))
        before = hopfield_energy(query, scenario.X, 8.0)
        after = hopfield_energy(hopfield_update(query, scenario.X, 8.0), scenario.X, 8.0)
        assert after <= before + 1e-6


def test_e2e_pattern_completion_and_blend(scenario):
    # Well separated: one step completes a noisy query onto the stored pattern.
    noisy = _at_cosine(scenario.distinct["ci-runners"], 0.6, seed=11)
    completed = _unit(hopfield_update(noisy, scenario.X, 8.0))
    assert completed @ scenario.distinct["ci-runners"] > 0.95

    # Multiplicity: the readout is an even blend across the near-duplicate cluster, matching no
    # one member more than the others and ignoring the unrelated facts.
    blend = _unit(hopfield_update(_unit(sum(scenario.key_facts.values())), scenario.X, 8.0))
    to_keys = [blend @ scenario.key_facts[n] for n in KEY_FACTS]
    to_distinct = [blend @ scenario.distinct[n] for n in DISTINCT_FACTS]
    assert min(to_keys) > 0.9 and (max(to_keys) - min(to_keys)) < 0.15
    assert max(to_distinct) < 0.3


def test_e2e_normalize_false_allows_zero_and_ranks_by_dot():
    raw = BoltzmannMemory(dim=4, normalize=False)
    assert raw.write(np.zeros(4), "z") == "mem-0"  # no direction needed when not normalizing
    raw.write(np.array([2.0, 0.0, 0.0, 0.0]), "x")
    raw.write(np.array([0.0, 3.0, 0.0, 0.0]), "y")
    assert raw.read(np.array([5.0, 0.0, 0.0, 0.0]), k=2).items[0] == "x"


def test_e2e_k_greater_than_n_clamps(scenario):
    query = _at_cosine(scenario.distinct["staging-db"], 0.8, seed=7)
    assert len(scenario.mem.read(query, k=100).items) == len(ORDER)


def test_e2e_boundary_errors_at_bam_api(scenario):
    empty = BoltzmannMemory(dim=4)
    with pytest.raises(ValueError, match="empty store"):
        empty.read(np.ones(4))
    with pytest.raises(ValueError, match="empty store"):
        empty.energy(np.ones(4))
    with pytest.raises(ValueError, match="shape"):
        scenario.mem.write(np.ones(3), "x")
    with pytest.raises(ValueError, match="zero vector"):
        scenario.mem.write(np.zeros(DIM), "x")
