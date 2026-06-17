# Boltzmann Associative Memory (BAM)

**The energy-based associative-memory showcase for the
[`confidence-gate`](https://github.com/DOWingard/confidence-gate) gate.** BAM embeds the gate
in a from-scratch modern-Hopfield store, realizes the full Boltzmann/energy theory the gate is
the confidence signal *of*, and maps the capacity / interference phase boundary the flag
detects.

The gate is the shipped, proven deliverable — it lives upstream as its own installable tool.
BAM is the depth and context around it: a stateful energy memory that makes the gate's claim
physical. A blended, untrustworthy recall is a **metastable state** of an energy function;
this store makes that state visible and measurable, and the experiments map exactly where it
takes over.

## Relationship to `confidence-gate` (the dependency)

BAM **depends on** `confidence-gate` as an ordinary installable package and **imports it,
never reimplements it**. The dependency is one-way: BAM → `confidence-gate`; the gate knows
nothing about BAM.

- **Imported and used unchanged:** `boltzmann_weights` (the softmax / Boltzmann distribution),
  `retrieval_confidence` (the gate, called on every read), `Confidence` (its verdict), and the
  published defaults `DEFAULT_BETA`, `DEFAULT_TAU_ENTROPY`, `DEFAULT_TAU_TOP1`.
- **Defaults are imported, never copied.** `BoltzmannMemory` defaults its `beta` and
  thresholds to those constants, so there is one source of truth and no calibration drift.
- **What BAM adds** is what the gate deliberately omits: the energy function `E(ξ)`, the
  one-step Hopfield update (the energy-minimizing readout), the stateful store, and the
  capacity / interference experiments.

## The energy model — the depth the gate omits

The gate justifies its flag with one identity: `softmax(β·scores)` is the Boltzmann
distribution over stored memories at inverse-temperature `β`. BAM carries the rest of that
physics, because here the store *is* the energy model.

With `X ∈ ℝ^{d×N}` the memory matrix (columns `x₁..x_N` are the ℓ2-normalized stored
patterns), `ξ ∈ ℝ^d` the ℓ2-normalized query, `β > 0` the inverse temperature, and
`s = Xᵀξ` the cosine similarity scores:

```
Boltzmann distribution    p = softmax(β·s)                      # imported from the gate

energy function           E(ξ) = −lse(β, s) + ½‖ξ‖² + const
                          lse(β, s) = β⁻¹ · log Σ_i exp(β·s_i)
                          const = β⁻¹·log N + ½·M²,   M = max_i ‖x_i‖

one Hopfield update       update(ξ) = X·p = X·softmax(β·Xᵀξ)     # the energy-minimizing readout
```

`update(ξ)` is a convex combination of the stored patterns — the energy-minimizing readout,
the modern-Hopfield retrieval step (Ramsauer et al., 2020). One step is the CCCP minimizer of
`E`, so the energy never increases under it and converges (typically in a single step for
well-separated patterns). The `const` term is constant in `ξ`; it sets the floor that makes
`E ≥ 0` and changes neither the update nor the descent.

**The metastability story — what the flag detects, made physical.** A high-entropy / low-top1
read corresponds to the state settling into a **metastable basin**: a mixture of several
near-degenerate memories whose readout `X·p` matches no single stored fact. A low-entropy /
high-top1 read is a crisp single-memory attractor. The gate flags the former; the experiments
below exhibit and quantify the transition.

## Install

```bash
git clone https://github.com/DOWingard/boltzmann-associative-memory
cd boltzmann-associative-memory
python -m venv .venv
.venv/bin/python -m pip install -e ".[experiments]"   # resolves confidence-gate from git
```

The core store needs only `numpy` and `confidence-gate`; the `[experiments]` extra adds
`matplotlib` for the figures.

## Quickstart — the store

`BoltzmannMemory` is an in-memory store over embedding vectors you supply (the embedding
backend is injected, never hard-coupled). On every read it calls the gate unchanged and
returns its verdict alongside the energy of the read. This example is self-contained — it
builds the vectors with numpy so it runs as-is; in practice they come from your embedding
model (`sentence-transformers`, an API, …).

```python
import numpy as np
from bam import BoltzmannMemory

# A and B are near-duplicate memories; C is well separated.
rng = np.random.default_rng(0)
shared = rng.normal(size=64)
A = shared + 0.05 * rng.normal(size=64)   # "the deploy key rotated on Tuesday"
B = shared + 0.05 * rng.normal(size=64)   # "the API key rotated on Tuesday" (near-duplicate)
C = rng.normal(size=64)                    # "the database was migrated in March" (unrelated)

mem = BoltzmannMemory(dim=64)              # beta=8, tau=0.5 imported from confidence-gate
mem.write(A, {"id": "deploy-key"})
mem.write(B, {"id": "api-key"})
mem.write(C, {"id": "db-migration"})

# A query near the A/B midpoint blends two memories — the gate flags it.
blend = mem.read((A + B) / 2, k=3)
print(blend.confidence.ambiguous, round(blend.confidence.top1, 2))   # True 0.5

# A query near a well-separated memory is a crisp single-memory recall.
crisp = mem.read(C + 0.05 * rng.normal(size=64), k=3)
print(crisp.confidence.ambiguous, crisp.items[0])                    # False {'id': 'db-migration'}
```

Each `read` returns a `RetrievalResult` with `.items` (top-k payloads, ranked by Boltzmann
weight), `.confidence` (the gate's verdict — `.p`, `.top1`, `.norm_entropy`, `.ambiguous`),
and `.energy` (`E(ξ)`, the modern-Hopfield energy of the read). Act on the flag:

```python
if blend.confidence.ambiguous:
    ...  # the read blends several memories — refuse, ask, or retrieve more context;
         # don't confabulate over a memory that doesn't exist
```

The blended readout vector `X·p` is not part of the result — agents act on the payloads and
the flag, not on a vector that matches no stored fact. When you want it (for the energy theory,
or to complete a noisy query to its attractor), the energy core exposes it directly. It works
on a `d×N` matrix whose columns are the ℓ2-normalized patterns:

```python
import numpy as np
from bam import hopfield_energy, hopfield_update

patterns = np.random.default_rng(0).normal(size=(3, 64))
X = (patterns / np.linalg.norm(patterns, axis=1, keepdims=True)).T   # d×N, unit columns
xi = X[:, 2].copy()                                                  # query = stored pattern 2

readout = hopfield_update(xi, X, beta=8.0)    # X·softmax(β·Xᵀξ), the energy-minimizing step
energy  = hopfield_energy(xi, X, beta=8.0)    # E(ξ)
print(round(energy, 3), round(readout @ xi / np.linalg.norm(readout), 3))   # 0.137 1.0
```

For a well-separated set, one step already lands on the stored pattern (cosine `1.0`) — exact
recall; in the multiplicity regime the readout is the metastable blend instead.

For a fuller narrated walkthrough of this scenario — store, crisp recall, the flagged
near-duplicate cluster, and completion — run `python examples/agent_memory.py`.

## The experiments — E1–E3

Reproduce all three from a single command (writes `assets/e1.png`..`e3.png`):

```bash
python -m experiments
```

The pattern sets are synthetic and seeded, so the experiments isolate the *mechanism* from any
particular embedding model.

### E1 — exact recall

Store well-separated patterns and query each with its own vector at the default `β`: every read
is a crisp single-memory recall (recall@1 = 1, top1 ≈ 1, entropy ≈ 0, nothing flagged). This is
the associative-memory regime — the clean corner the gate passes through untouched.

![E1 — exact recall](assets/e1.png)

### E2 — β sweep

Fix one pattern set and one query, sweep the inverse temperature: low `β` is a near-uniform
blend (high entropy, low top1); high `β` is a sharp recall (entropy → 0, top1 → 1). `β` is the
single dial, and the published default `β = 8` sits firmly in the recall regime.

![E2 — β sweep](assets/e2.png)

### E3 — multiplicity / capacity phase boundary

Sweep the number of near-degenerate competitors a query blends, at several candidate-set sizes,
and map the gate's ambiguous-rate. The boundary between crisp recall (one or two competitors)
and blended collapse (several) is the capacity story the flag rests on — a read settling into a
metastable mixture of several memories.

![E3 — multiplicity phase boundary](assets/e3.png)

**Multiplicity coherence.** BAM foregrounds the **tail-multiplicity** regime — several
near-degenerate competitors, not a single 2-way near-tie. That is exactly the regime where
`confidence-gate`'s **E4** proves the entropy flag beats the top1−top2 score-gap baseline (the
gap is blind to everyone past #2; the whole-tail entropy is not). BAM does **not** re-prove
flag-vs-gap — that proof is owned upstream; see
[confidence-gate's E4](https://github.com/DOWingard/confidence-gate#the-proof--e4). A 2-way
midpoint, where the gap already suffices, is only a didactic minimal example here.

## API

```python
# bam.energy_core — pure numpy; reuses the gate's softmax. X is d×N (columns are patterns).
hopfield_energy(query, X, beta) -> float          # E(ξ)
hopfield_update(query, X, beta) -> np.ndarray     # one step → the energy-minimizing readout X·p

# bam.memory — the stateful store.
class BoltzmannMemory:
    def __init__(self, dim, beta=DEFAULT_BETA, normalize=True,
                 tau_entropy=DEFAULT_TAU_ENTROPY, tau_top1=DEFAULT_TAU_TOP1): ...
    def write(self, vector, payload) -> str:        # returns a memory id "mem-<n>"
    def read(self, query, k=5) -> RetrievalResult:  # calls the gate unchanged; k>N is clamped
    def energy(self, query) -> float:               # E(ξ)
    def __len__(self) -> int: ...

@dataclass(frozen=True)
class RetrievalResult:
    items: list          # top-k payloads, ordered by Boltzmann weight
    confidence: Confidence   # the exact object confidence_gate.retrieval_confidence returns
    energy: float            # E(ξ)
```

Boundary behavior is enforced at BAM's own API, so no gate-internal message ever leaks: an
empty-store `read`/`energy` raises a BAM `ValueError`; a wrong-length vector raises; a zero
vector under `normalize` raises (no direction — never a NaN); `k > N` is clamped, not an error.

## Scope

**In scope:** the energy function and one-step Hopfield update (`energy_core`); the in-memory
store over injected embeddings calling the gate unchanged (`BoltzmannMemory`); the E1–E3
capacity / interference experiments.

**Out of scope:** the gate itself (lives upstream in `confidence-gate`; imported, not rebuilt);
its E4 flag-vs-baseline proof (referenced, not rebuilt); an ANN engine (retrieval is dense
`Xᵀξ`, fine to ~10⁵ patterns), an embedding trainer, a RAG framework, anything distributed.

## Failure mode, made physical — the safety story

The gate's flag is what an agent acts on; this store shows the energy state behind it.
Concretely: two memories *A* (“the deploy key rotated on Tuesday”) and *B* (“the API key
rotated on Tuesday”) sit close in embedding space. A query near their midpoint produces a `p`
with mass split across *A* and *B* — high entropy, low top1, and a readout `X·p` that matches
neither: a metastable basin of the energy function. `read()` returns `confidence.ambiguous =
True`, and an agent (or an external guard) treats it as low-trust — refuse, ask, or retrieve
more context — instead of confabulating over a memory that doesn't exist. E1–E3 exhibit this
transition and quantify where it happens.

## References

- *Modern Methods in Associative Memory* (2025) — arXiv:2507.06211
- *Hopfield–Fenchel–Young Networks: A Unified Framework for Associative Memory Retrieval*
  (2025) — arXiv:2411.08590
- *Modern Hopfield Networks with Continuous-Time Memories* (2025) — arXiv:2502.10122
- Ramsauer et al., *Hopfield Networks Is All You Need* (2020 / ICLR 2021).
- Krotov & Hopfield, *Dense Associative Memory for Pattern Recognition* (2016).

## Development

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[experiments,test]"
.venv/bin/python -m pytest        # S1–S5: energy descent, exact recall, no-fork, boundaries, multiplicity
```
