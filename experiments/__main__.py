"""Reproduce E1-E3 from a single command: ``python -m experiments``.

Runs each experiment in turn, writing ``assets/e1.png`` .. ``assets/e3.png`` and printing a
short report. Exits nonzero if any experiment's self-check fails, so the command doubles as a
reproduction check (cf. ``python -m confidence_gate.eval.e4`` upstream).
"""

import sys

from experiments import e1_exact_recall, e2_beta_sweep, e3_multiplicity


def main() -> int:
    codes = []
    for experiment in (e1_exact_recall, e2_beta_sweep, e3_multiplicity):
        codes.append(experiment.main())
        print()
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
