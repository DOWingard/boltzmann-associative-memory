"""Contract for the experiment harness.

S3  Multiplicity drives ambiguity: raising the number of near-degenerate competitors a query
    blends monotonically raises the gate's ambiguous-rate, on the seeded synthetic patterns.
    This is the capacity / interference story E3 maps, and the regime confidence-gate's E4
    proves the flag wins in.
"""

from experiments.common import ambiguous_rate


def test_s3_multiplicity_monotonically_raises_ambiguous_rate():
    competitors = [1, 2, 3, 4, 5, 6]
    rates = [ambiguous_rate(m, n_filler=8, n_trials=400, seed=0) for m in competitors]

    # Non-decreasing across the sweep; the small epsilon absorbs seeded sampling wobble.
    for lower, higher in zip(rates, rates[1:]):
        assert higher >= lower - 0.03, f"ambiguous-rate dropped with more competitors: {rates}"

    # A clear rise from a crisp single-memory recall to a blended, flagged read.
    assert rates[0] < 0.1, f"one competitor should rarely be ambiguous: {rates}"
    assert rates[-1] > 0.8, f"many competitors should almost always be ambiguous: {rates}"
