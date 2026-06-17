"""E1 - exact recall: the associative-memory regime.

Store N well-separated patterns in a ``BoltzmannMemory``, query each with its own stored
vector at the default beta, and confirm the read is a crisp single-memory recall: recall@1 =
1, top1 ~ 1, norm_entropy ~ 0, nothing flagged ambiguous. This is the clean corner of the
phase diagram E3 maps - the regime the gate passes through untouched. E1 is the one experiment
driven through the stateful store; E2/E3 operate on constructed scores directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from confidence_gate import DEFAULT_BETA

from bam import BoltzmannMemory
from experiments.common import DEFAULT_DIM, make_patterns


@dataclass(frozen=True)
class E1Result:
    """Outcome of E1.

    Attributes:
        recall_at_1: fraction of self-queries whose top item is the queried memory.
        mean_top1: mean dominant-memory mass across the self-queries.
        mean_norm_entropy: mean normalized entropy across the self-queries.
        n_ambiguous: how many self-queries the gate flagged (expected 0).
        top1: per-query top1 mass.
        norm_entropy: per-query normalized entropy.
        example_p: the Boltzmann distribution of one representative self-query (one spike).
    """

    recall_at_1: float
    mean_top1: float
    mean_norm_entropy: float
    n_ambiguous: int
    top1: np.ndarray
    norm_entropy: np.ndarray
    example_p: np.ndarray


def evaluate(
    n: int = 12, dim: int = DEFAULT_DIM, beta: float = DEFAULT_BETA, seed: int = 0
) -> E1Result:
    """Store ``n`` well-separated patterns and read each back with its own vector."""
    patterns = make_patterns(n, dim, correlation=0.0, seed=seed)
    mem = BoltzmannMemory(dim=dim, beta=beta)
    ids = [mem.write(p, f"mem-{i}") for i, p in enumerate(patterns)]

    top1 = np.empty(n)
    norm_entropy = np.empty(n)
    hits = 0
    n_ambiguous = 0
    example_p = None
    for i, p in enumerate(patterns):
        res = mem.read(p, k=1)
        top1[i] = res.confidence.top1
        norm_entropy[i] = res.confidence.norm_entropy
        hits += int(res.items[0] == ids[i])
        n_ambiguous += int(res.confidence.ambiguous)
        if i == 0:
            example_p = res.confidence.p

    return E1Result(
        recall_at_1=hits / n,
        mean_top1=float(top1.mean()),
        mean_norm_entropy=float(norm_entropy.mean()),
        n_ambiguous=n_ambiguous,
        top1=top1,
        norm_entropy=norm_entropy,
        example_p=example_p,
    )


def make_figure(result: E1Result, path: str = "assets/e1.png") -> str:
    """Render the two-panel E1 figure to ``path`` and return it. Imports matplotlib locally."""
    import os

    import matplotlib

    matplotlib.use("Agg")  # headless: write a file, never open a window
    import matplotlib.pyplot as plt

    fig, (ax_read, ax_dist) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_read.scatter(result.norm_entropy, result.top1, s=60, color="C0", zorder=3)
    ax_read.set_xlim(-0.05, 1.0)
    ax_read.set_ylim(0.0, 1.05)
    ax_read.set_xlabel("normalized entropy")
    ax_read.set_ylabel("top1 mass")
    ax_read.set_title(f"Every self-query is a crisp recall (recall@1 = {result.recall_at_1:.0%})")
    ax_read.axhline(0.5, color="gray", lw=1, ls=":")
    ax_read.axvline(0.5, color="gray", lw=1, ls=":")

    ax_dist.bar(np.arange(result.example_p.size), result.example_p, color="C0")
    ax_dist.set_xlabel("stored memory")
    ax_dist.set_ylabel("Boltzmann weight p")
    ax_dist.set_title("Read distribution: a single-memory attractor")

    fig.suptitle(
        f"E1 - exact recall (N={result.top1.size}, beta={DEFAULT_BETA:g}): "
        f"mean top1 {result.mean_top1:.3f}, mean entropy {result.mean_norm_entropy:.3f}, "
        f"{result.n_ambiguous} ambiguous"
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> int:
    """Reproduce E1: evaluate, report, write the figure. Returns 0 when every self-query is an
    unambiguous exact recall. Run with ``python -m experiments.e1_exact_recall``."""
    result = evaluate()
    passed = result.recall_at_1 == 1.0 and result.n_ambiguous == 0

    print("E1 - exact recall (well-separated patterns, default beta)")
    print(f"  recall@1          {result.recall_at_1:.3f}")
    print(f"  mean top1         {result.mean_top1:.4f}")
    print(f"  mean norm_entropy {result.mean_norm_entropy:.4f}")
    print(f"  ambiguous reads   {result.n_ambiguous}")
    path = make_figure(result)
    print(f"  figure written    {path}")
    print(f"  RESULT            {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
