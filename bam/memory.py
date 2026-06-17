"""The stateful Boltzmann associative-memory store.

Holds l2-normalized pattern vectors plus their payloads and, on every read, calls the
confidence gate unchanged to get the trust flag. Three boundaries are deliberate:

* it does **not** fork the gate's logic — it passes the scores straight through to
  ``retrieval_confidence`` (S4);
* it does **not** restate the energy formula — it delegates to ``energy_core`` (one
  definition of the energy, decision 0.3);
* boundary errors are raised **here**, at BAM's API, before the gate is ever called, so a
  BAM caller never sees a gate-internal message (decision 0.6 / S5).

Defaults for ``beta`` and the thresholds are imported from ``confidence_gate`` — the single
source of truth E4 calibrated — never copied, so there is no calibration drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from confidence_gate import (
    DEFAULT_BETA,
    DEFAULT_TAU_ENTROPY,
    DEFAULT_TAU_TOP1,
    Confidence,
    retrieval_confidence,
)

from bam.energy_core import hopfield_energy


@dataclass(frozen=True)
class RetrievalResult:
    """One read of the store.

    Attributes:
        items: the top-k payloads, ordered by Boltzmann weight (descending).
        confidence: the exact object ``confidence_gate.retrieval_confidence`` returns for this
            read — the gate's verdict, unmodified.
        energy: ``E(xi)`` for the query against the stored patterns, via
            ``energy_core.hopfield_energy``.
    """

    items: list[Any]
    confidence: Confidence
    energy: float


class BoltzmannMemory:
    """An in-memory modern-Hopfield store over injected embedding vectors.

    ``beta`` is fixed at construction (the energy model's inverse temperature); the thresholds
    parameterize the gate's ambiguity flag. All three default to the E4-calibrated values
    imported from ``confidence_gate``.
    """

    def __init__(
        self,
        dim: int,
        beta: float = DEFAULT_BETA,
        normalize: bool = True,
        tau_entropy: float = DEFAULT_TAU_ENTROPY,
        tau_top1: float = DEFAULT_TAU_TOP1,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be a positive integer; got {dim}")
        self.dim = int(dim)
        self.beta = float(beta)
        self.normalize = bool(normalize)
        self.tau_entropy = float(tau_entropy)
        self.tau_top1 = float(tau_top1)
        self._vectors: list[np.ndarray] = []
        self._payloads: list[Any] = []

    def __len__(self) -> int:
        return len(self._vectors)

    def _as_unit_vector(self, vector: np.ndarray) -> np.ndarray:
        """Validate shape and (when ``normalize``) l2-normalize, raising a BAM ValueError on a
        wrong-length vector or a zero vector with no direction — never emitting NaNs."""
        v = np.asarray(vector, dtype=float)
        if v.shape != (self.dim,):
            raise ValueError(f"vector must have shape ({self.dim},); got {v.shape}")
        if not self.normalize:
            return v
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            raise ValueError("cannot normalize a zero vector: it has no direction")
        return v / norm

    def write(self, vector: np.ndarray, payload: Any) -> str:
        """Store ``vector`` (l2-normalized when ``normalize``) with its ``payload``; return its
        memory id ``"mem-<n>"``."""
        v = self._as_unit_vector(vector)
        memory_id = f"mem-{len(self._vectors)}"
        self._vectors.append(v)
        self._payloads.append(payload)
        return memory_id

    def read(self, query: np.ndarray, k: int = 5) -> RetrievalResult:
        """Read the store: score the query against every pattern, call the gate unchanged for
        the trust flag, and return the top-``k`` payloads (clamped to N) with the energy.

        ``k`` larger than the number of stored memories is clamped, not an error.
        """
        xi = self._as_unit_vector(query)
        if len(self) == 0:
            raise ValueError(
                "cannot read from an empty store: write at least one memory first"
            )
        X = np.stack(self._vectors, axis=1)  # d x N
        scores = X.T @ xi
        conf = retrieval_confidence(scores, self.beta, self.tau_entropy, self.tau_top1)
        order = np.argsort(-conf.p)[: min(k, len(self))]
        items = [self._payloads[i] for i in order]
        energy = hopfield_energy(xi, X, self.beta)
        return RetrievalResult(items=items, confidence=conf, energy=energy)

    def energy(self, query: np.ndarray) -> float:
        """Return ``E(xi)`` for ``query`` against the stored patterns (decision 0.3: delegated
        to ``energy_core``, the single definition of the energy)."""
        xi = self._as_unit_vector(query)
        if len(self) == 0:
            raise ValueError(
                "cannot compute energy on an empty store: write at least one memory first"
            )
        X = np.stack(self._vectors, axis=1)
        return hopfield_energy(xi, X, self.beta)
