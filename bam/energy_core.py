"""Pure-numpy energy core for the modern-Hopfield store.

Adds the two pieces the confidence gate deliberately omits — the energy function ``E(xi)``
and the one-step Hopfield update (the energy-minimizing readout) — on top of the gate's
softmax, which is reused unchanged so the Boltzmann distribution has a single definition
across both packages. numpy plus that one import; no I/O.

The math (Ramsauer et al., 2020), with ``X`` in R^{d x N} whose columns are the
l2-normalized stored patterns, ``xi`` in R^d, ``beta > 0``, and ``s = X^T xi`` the
similarity scores::

    E(xi)        = -lse(beta, s) + 1/2 ||xi||^2 + const
    lse(beta, s) = beta^-1 log sum_i exp(beta s_i)
    const        = beta^-1 log N + 1/2 M^2,   M = max_i ||x_i||

    update(xi)   = X softmax(beta s) = X p     # one CCCP step; E(update(xi)) <= E(xi)

``const`` is constant in ``xi``, so it changes neither the update nor the descent; it sets
the floor that makes ``E >= 0``, completing the energy picture the gate's flag is the
confidence signal of.
"""

from __future__ import annotations

import numpy as np

from confidence_gate import boltzmann_weights


def _lse(scores: np.ndarray, beta: float) -> float:
    """``beta^-1 log sum_i exp(beta s_i)``, shifted by the max for numerical stability."""
    z = beta * scores
    m = float(z.max())
    return (m + float(np.log(np.sum(np.exp(z - m))))) / beta


def hopfield_energy(query: np.ndarray, X: np.ndarray, beta: float) -> float:
    """Modern-Hopfield energy ``E(xi)`` of ``query`` against pattern matrix ``X`` (d x N,
    columns are the stored patterns) at inverse temperature ``beta``. Pure; numpy only.

    The energy is evaluated at ``query`` as given — including off the unit sphere, where an
    update lands — since the ``1/2 ||xi||^2`` term keeps ``E`` defined there.
    """
    xi = np.asarray(query, dtype=float)
    X = np.asarray(X, dtype=float)
    s = X.T @ xi
    n = X.shape[1]
    max_sq_norm = float(np.max(np.sum(X * X, axis=0)))
    const = np.log(n) / beta + 0.5 * max_sq_norm
    return -_lse(s, beta) + 0.5 * float(xi @ xi) + const


def hopfield_update(query: np.ndarray, X: np.ndarray, beta: float) -> np.ndarray:
    """One modern-Hopfield step ``X softmax(beta X^T xi)`` — the energy-minimizing readout.

    Reuses ``confidence_gate.boltzmann_weights`` for the softmax so the Boltzmann distribution
    has exactly one definition across both packages. Returns the blended d-vector ``X p``, a
    convex combination of the stored patterns.
    """
    xi = np.asarray(query, dtype=float)
    X = np.asarray(X, dtype=float)
    p = boltzmann_weights(X.T @ xi, beta)
    return X @ p
