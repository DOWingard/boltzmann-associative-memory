"""Seeded synthetic patterns shared by E1-E3 and the S3 contract.

Two constructions, both reproducible from a seed and depending only on numpy + the gate:

* ``make_patterns`` — n l2-normalized patterns with a tunable inter-pattern ``correlation``.
  Well-separated at ``correlation=0`` (E1's exact-recall regime); pulled toward a shared
  direction as it rises (E2's competitors).
* ``multiplicity_scores`` — the similarity scores of ONE query that is near-degenerate with
  ``n_competitors`` stored patterns and near-orthogonal to ``n_filler`` filler patterns. This
  is the **multiplicity regime** the gate's flag is grounded in (confidence-gate's E4 proves
  the flag beats the score gap exactly here): raising ``n_competitors`` spreads the Boltzmann
  read across more near-equal candidates, so its entropy rises and top1 falls.

``ambiguous_rate`` averages the gate's flag over many seeded multiplicity queries — the
statistic E3 maps and S3 pins down.
"""

from __future__ import annotations

import numpy as np

from confidence_gate import (
    DEFAULT_BETA,
    DEFAULT_TAU_ENTROPY,
    DEFAULT_TAU_TOP1,
    retrieval_confidence,
)

DEFAULT_DIM = 64
NOISE_SIGMA = 0.05  # per-score observation noise; gives seed-to-seed variation in the read


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def make_patterns(
    n: int, dim: int = DEFAULT_DIM, *, correlation: float = 0.0, seed: int = 0
) -> np.ndarray:
    """Return ``n`` l2-normalized patterns as rows (``n x dim``).

    ``correlation`` in ``[0, 1)`` pulls every pattern toward one shared random direction, so 0
    is a near-orthogonal (well-separated) set and higher values raise inter-pattern similarity
    (interference). Reproducible from ``seed``.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, dim))
    if correlation > 0.0:
        shared = _unit(rng.normal(size=dim))
        base = (1.0 - correlation) * base + correlation * shared
    return base / np.linalg.norm(base, axis=1, keepdims=True)


def multiplicity_scores(
    n_competitors: int,
    *,
    n_filler: int = 8,
    dim: int = DEFAULT_DIM,
    similarity: float = 0.9,
    noise: float = NOISE_SIGMA,
    seed: int = 0,
) -> np.ndarray:
    """Similarity scores ``X @ q`` for one query in the multiplicity regime.

    The query ``q`` is near-degenerate with ``n_competitors`` patterns (each built as
    ``similarity * q + sqrt(1 - similarity^2) * e_i`` for a fresh direction ``e_i`` orthogonal
    to ``q``, so every competitor sits at cosine ``similarity`` to the query and they cluster
    together) and near-orthogonal to ``n_filler`` filler patterns. Observation noise of scale
    ``noise`` is added to every score. Returns ``float[n_competitors + n_filler]``.

    The number of competitors is the dial: one competitor is a crisp recall; several
    near-degenerate competitors blend into a high-entropy read that matches no single pattern.
    """
    rng = np.random.default_rng(seed)
    q = _unit(rng.normal(size=dim))
    competitors = np.empty((n_competitors, dim))
    for i in range(n_competitors):
        e = rng.normal(size=dim)
        e = _unit(e - (e @ q) * q)  # component orthogonal to q
        competitors[i] = similarity * q + np.sqrt(1.0 - similarity**2) * e
    filler = rng.normal(size=(n_filler, dim))
    filler /= np.linalg.norm(filler, axis=1, keepdims=True)
    X = np.vstack([competitors, filler])
    scores = X @ q
    scores += rng.normal(0.0, noise, size=scores.shape)
    return scores


def ambiguous_rate(
    n_competitors: int,
    *,
    n_filler: int = 8,
    dim: int = DEFAULT_DIM,
    similarity: float = 0.9,
    noise: float = NOISE_SIGMA,
    beta: float = DEFAULT_BETA,
    tau_entropy: float = DEFAULT_TAU_ENTROPY,
    tau_top1: float = DEFAULT_TAU_TOP1,
    n_trials: int = 300,
    seed: int = 0,
) -> float:
    """Fraction of ``n_trials`` seeded multiplicity queries the gate flags ``ambiguous``.

    Each trial draws an independent query (child seed from ``seed``) with ``n_competitors``
    near-degenerate competitors and reads its confidence through the gate unchanged.
    """
    children = np.random.SeedSequence(seed).spawn(n_trials)
    flags = [
        retrieval_confidence(
            multiplicity_scores(
                n_competitors,
                n_filler=n_filler,
                dim=dim,
                similarity=similarity,
                noise=noise,
                seed=child,
            ),
            beta,
            tau_entropy,
            tau_top1,
        ).ambiguous
        for child in children
    ]
    return float(np.mean(flags))
