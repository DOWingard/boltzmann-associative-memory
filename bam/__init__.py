"""BAM — Boltzmann Associative Memory.

The energy-based associative-memory showcase for the ``confidence-gate`` gate: a from-scratch
modern-Hopfield store that realizes the Boltzmann/energy theory the gate is the confidence
signal of. ``energy_core`` adds the energy function and the one-step Hopfield update the gate
omits; ``memory.BoltzmannMemory`` is the stateful store that calls the gate unchanged on
every read.
"""

from bam.energy_core import hopfield_energy, hopfield_update
from bam.memory import BoltzmannMemory, RetrievalResult

__version__ = "0.1.0"

__all__ = [
    "hopfield_energy",
    "hopfield_update",
    "BoltzmannMemory",
    "RetrievalResult",
]
