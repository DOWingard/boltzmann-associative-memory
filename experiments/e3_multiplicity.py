"""E3 - multiplicity / capacity: the phase boundary the flag detects.

Sweep the number of near-degenerate competitors a query blends, at several filler counts N,
and map the gate's ambiguous-rate. The boundary between crisp recall (few competitors) and
blended collapse (many) is the capacity story underpinning the flag: a read settling into a
metastable mixture of several memories matches no single stored fact. confidence-gate's E4
proves the flag beats the score-gap baseline in exactly this tail-multiplicity regime; E3
maps where the transition happens.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.common import ambiguous_rate

COMPETITORS = (1, 2, 3, 4, 5, 6, 7, 8)
FILLER_COUNTS = (4, 8, 16)  # total candidates N = competitors + filler


@dataclass(frozen=True)
class E3Result:
    """Outcome of E3.

    Attributes:
        competitors: the swept competitor counts (the multiplicity dial).
        rate_by_filler: ``{n_filler: ambiguous-rate per competitor count}`` - one phase curve
            per filler count, so the boundary's dependence on N is visible.
    """

    competitors: tuple
    rate_by_filler: dict


def evaluate(
    competitors: tuple = COMPETITORS,
    filler_counts: tuple = FILLER_COUNTS,
    n_trials: int = 300,
    seed: int = 0,
) -> E3Result:
    """Map the ambiguous-rate over the competitor sweep at each filler count."""
    rate_by_filler = {
        n_filler: np.array(
            [
                ambiguous_rate(m, n_filler=n_filler, n_trials=n_trials, seed=seed)
                for m in competitors
            ]
        )
        for n_filler in filler_counts
    }
    return E3Result(competitors=competitors, rate_by_filler=rate_by_filler)


def make_figure(result: E3Result, path: str = "assets/e3.png") -> str:
    """Render the E3 phase-boundary figure to ``path`` and return it. Imports matplotlib
    locally."""
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for n_filler, rates in result.rate_by_filler.items():
        n_total = n_filler + np.array(result.competitors)
        ax.plot(
            result.competitors,
            rates,
            marker="o",
            label=f"{n_filler} filler (N={n_total.min()}..{n_total.max()})",
        )
    ax.axhline(0.5, color="gray", lw=1, ls=":", label="ambiguous-rate = 0.5")
    ax.set_xlabel("near-degenerate competitors the query blends")
    ax.set_ylabel("ambiguous-rate (gate flag)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("E3 - the multiplicity phase boundary: crisp recall -> blended collapse")
    ax.legend(loc="center right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> int:
    """Reproduce E3: evaluate, report, write the figure. Returns 0 when every phase curve is
    monotone non-decreasing and spans the transition (low at one competitor, high at the most).
    Run with ``python -m experiments.e3_multiplicity``."""
    result = evaluate()

    monotone = True
    spans = True
    for rates in result.rate_by_filler.values():
        monotone = monotone and bool(np.all(np.diff(rates) >= -0.03))
        spans = spans and (rates[0] < 0.1 and rates[-1] > 0.8)
    passed = monotone and spans

    print("E3 - multiplicity phase boundary (ambiguous-rate vs competitors, per filler count)")
    print(f"  competitors        {list(result.competitors)}")
    for n_filler, rates in result.rate_by_filler.items():
        print(f"  filler={n_filler:>2}          {[round(float(r), 2) for r in rates]}")
    path = make_figure(result)
    print(f"  figure written     {path}")
    print(f"  RESULT             {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
