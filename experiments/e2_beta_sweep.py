"""E2 - beta sweep: the recall <-> blend transition.

Fix one pattern set and one query, sweep the inverse temperature beta, and read the
distribution's normalized entropy and top1 mass at each beta. Low beta -> a near-uniform blend
(high entropy, low top1); high beta -> a sharp recall (low entropy, top1 -> 1). beta is the
single dial confidence-gate calibrated; E2 is its effect made visible, on a constructed score
vector (no store needed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from confidence_gate import DEFAULT_BETA, retrieval_confidence

from experiments.common import DEFAULT_DIM, make_patterns


@dataclass(frozen=True)
class E2Result:
    """Outcome of E2.

    Attributes:
        betas: the swept inverse temperatures (log-spaced).
        norm_entropy: normalized entropy of the read at each beta.
        top1: dominant-memory mass of the read at each beta.
        scores: the fixed similarity scores the sweep reads (one query vs the pattern set).
    """

    betas: np.ndarray
    norm_entropy: np.ndarray
    top1: np.ndarray
    scores: np.ndarray


def evaluate(
    n: int = 10, dim: int = DEFAULT_DIM, correlation: float = 0.5, seed: int = 1
) -> E2Result:
    """Build one correlated pattern set, query it with a stored pattern, and sweep beta over
    the fixed scores. Correlation gives the query genuine competitors so the transition is
    visible rather than a step at the lowest beta."""
    patterns = make_patterns(n, dim, correlation=correlation, seed=seed)
    query = patterns[0]
    scores = patterns @ query  # cosine similarities; scores[0] == 1

    betas = np.logspace(-1.0, 1.6, 40)  # ~0.1 .. ~40
    norm_entropy = np.empty(betas.size)
    top1 = np.empty(betas.size)
    for j, beta in enumerate(betas):
        conf = retrieval_confidence(scores, float(beta))
        norm_entropy[j] = conf.norm_entropy
        top1[j] = conf.top1

    return E2Result(betas=betas, norm_entropy=norm_entropy, top1=top1, scores=scores)


def make_figure(result: E2Result, path: str = "assets/e2.png") -> str:
    """Render the E2 figure to ``path`` and return it. Imports matplotlib locally."""
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(result.betas, result.norm_entropy, marker="o", color="C0", label="normalized entropy")
    ax.plot(result.betas, result.top1, marker="s", color="C1", label="top1 mass")
    ax.axvline(DEFAULT_BETA, color="gray", ls=":", label=f"default beta = {DEFAULT_BETA:g}")
    ax.set_xscale("log")
    ax.set_xlabel("inverse temperature beta")
    ax.set_ylabel("read statistic")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("E2 - the recall <-> blend transition as beta sweeps")
    ax.legend(loc="center left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> int:
    """Reproduce E2: evaluate, report, write the figure. Returns 0 when the read sharpens with
    beta (entropy falls, top1 rises from the low-beta blend to the high-beta recall). Run with
    ``python -m experiments.e2_beta_sweep``."""
    result = evaluate()
    sharpens = (
        result.norm_entropy[0] > result.norm_entropy[-1]
        and result.top1[-1] > result.top1[0]
    )

    print("E2 - beta sweep (fixed correlated patterns, one query)")
    print(f"  beta range        {result.betas[0]:.2f} .. {result.betas[-1]:.2f}")
    print(f"  entropy  low->high beta  {result.norm_entropy[0]:.3f} -> {result.norm_entropy[-1]:.3f}")
    print(f"  top1     low->high beta  {result.top1[0]:.3f} -> {result.top1[-1]:.3f}")
    path = make_figure(result)
    print(f"  figure written    {path}")
    print(f"  RESULT            {'PASS' if sharpens else 'FAIL'}")
    return 0 if sharpens else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
