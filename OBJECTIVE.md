# Boltzmann Associative Memory (BAM)

**The energy-based associative-memory showcase for the `confidence-gate` gate. Embeds the gate in a from-scratch modern-Hopfield store, realizes the full Boltzmann/energy theory the gate is the confidence signal *of*, and maps the capacity/interference phase boundary the flag detects.**

---

## 1. North Star

BAM is the **showcase and experiment harness** for the confidence gate built in the `confidence-gate` project (`github.com/DOWingard/confidence-gate`). It **depends on that package — it does not reimplement the gate.** It demonstrates the full energy model end-to-end (the energy function, the one-step Hopfield update, the energy-minimizing readout), runs the capacity / interference experiments (E1–E3) the gate's flag is grounded in, and **uses the β / τ that the tool's E4 calibrated** as its store defaults.

The point of this repo is depth and context, not the deliverable trust signal — that already ships, proven, upstream. Here, the from-scratch energy memory shows *why* the flag means what it means: blended recall is a **metastable state** of an energy function, and this store makes that state visible and measurable.

---

## 2. Relationship to the tool (the dependency)

- **Depends on** `confidence-gate`, pulled in as an ordinary installable dependency so this repo is **self-contained** — it needs no sibling checkout sitting next to it. Declared in `pyproject.toml` as `confidence-gate @ git+https://github.com/DOWingard/confidence-gate` (swap to a PyPI version pin once published); `pip install -e .` resolves it into BAM's own environment.
- **Imports from `confidence_gate`, never reimplements:** `boltzmann_weights`, `normalized_entropy`, `retrieval_confidence`, `Confidence`. (Note: the import package is `confidence_gate`; `retrieval_confidence` is the gate *function* within it.)
- **Uses the results of E4:** the calibrated β and thresholds become this store's defaults; the gate is called unchanged on every read; E4's AUC-vs-baseline result is cited as the validation of the flag this store surfaces.
- **Adds what the tool deliberately omits:** the energy function `E(ξ)`, the Hopfield retrieval dynamics, the stateful store, and the capacity / interference experiments.

Dependency direction is strictly one-way: BAM → `confidence-gate`. The tool knows nothing about BAM.

---

## 3. Why this exists — the full energy model

The tool justified the flag with the identity `softmax(β·scores) = Boltzmann distribution`. BAM carries the rest of that physics, which is first-class here because **the store *is* the energy model.**

Notation:

```
d        embedding dimension
N        number of stored memories
X ∈ ℝ^{d×N}   memory matrix; columns x_1..x_N are stored patterns (ℓ2-normalized)
ξ ∈ ℝ^d       query / state vector (ℓ2-normalized)
β > 0         inverse temperature   (T = 1/β)
s = Xᵀξ ∈ ℝ^N similarity scores (cosine, since vectors are normalized)
```

**Boltzmann distribution over memories** (from the tool; energy of memory i is ε_i = −s_i):

```
p = boltzmann_weights(s, β) = softmax(β s)          # imported from confidence-gate
```

**Energy function** (retrieval is its CCCP minimizer; E strictly decreases each step and converges, typically in one step for well-separated patterns):

```
E(ξ) = −lse(β, s) + ½‖ξ‖² + const,    lse(β, s) = β⁻¹ log Σ_i exp(β s_i)
const = β⁻¹ log N + ½ M²,             M = max_i ‖x_i‖
```

**One modern-Hopfield update step** (Ramsauer et al., 2020) — the energy-minimizing readout:

```
read(ξ) = X · p = X · softmax(β Xᵀ ξ)
```

`read(ξ)` is a convex combination of stored patterns. Note: the readout is a blended vector in ℝ^d — useful for the energy theory and for visualizing metastable mixtures, **not** something a text agent consumes; agents act on the payloads and the gate's flag.

**The metastability story (what the flag detects, made physical):** a high-entropy / low-top1 read corresponds to the state settling into a **metastable basin** — a mixture of several near-degenerate memories whose readout matches no single stored fact. Low entropy / high top1 is a crisp single-memory attractor. The gate flags the former; E1–E3 here exhibit and quantify it.

---

## 4. Architecture

```
boltzmann-associative-memory/
  bam/
    energy_core.py   # E(ξ), hopfield_update — the depth the tool omits (imports boltzmann_weights)
    memory.py        # BoltzmannMemory — stateful store; calls retrieval_confidence on every read
  experiments/
    e1_exact_recall.py
    e2_beta_sweep.py
    e3_capacity.py
  tests/             # S1–S4
  README.md
  pyproject.toml     # depends on: confidence-gate, numpy; [experiments] extra: matplotlib (+ optional embeddings)
```

Two layers:
- **`energy_core`** — pure functions adding the energy function and the one-step Hopfield update. Reuses `boltzmann_weights` from the tool for the distribution; adds `hopfield_energy` and `hopfield_update`. numpy-only, no I/O.
- **`BoltzmannMemory`** — the stateful store holding `X` + payloads. On `read`, it computes `s = Xᵀξ`, calls `retrieval_confidence(s)` (from the tool) for the flag, and `hopfield_energy` / readout locally. Embedding is injected, never hard-coupled.

---

## 5. Public API

```python
# bam/energy_core.py — pure functions (numpy only); reuses the tool's softmax.
def hopfield_energy(query: np.ndarray, X: np.ndarray, beta: float) -> float: ...
def hopfield_update(query: np.ndarray, X: np.ndarray, beta: float) -> np.ndarray: ...   # one step → readout

# bam/memory.py — stateful store; imports from confidence_gate.
class BoltzmannMemory:
    def __init__(self, dim: int, beta: float = 8.0, normalize: bool = True,
                 tau_entropy: float = 0.5, tau_top1: float = 0.5) -> None: ...   # defaults from E4
    def write(self, vector: np.ndarray, payload: Any) -> str: ...               # returns memory id
    def read(self, query: np.ndarray, k: int = 5) -> "RetrievalResult": ...     # wraps retrieval_confidence
    def energy(self, query: np.ndarray) -> float: ...                           # E(ξ)
    def __len__(self) -> int: ...

@dataclass(frozen=True)
class RetrievalResult:
    items: list[Any]          # top-k payloads, ordered by Boltzmann weight
    confidence: Confidence    # the gate's verdict — the exact object from confidence-gate
    energy: float             # E(ξ)
    readout: np.ndarray       # X·p, the energy-minimizing blended vector (theory/visualization; not for agents)
```

Design rules: β and thresholds default to the E4-calibrated values and remain constructor params; embedding backend injected; any hosted-embedding API key env-only with fail-fast.

---

## 6. Scope

### In scope
- `energy_core`: the energy function `E(ξ)` and one-step Hopfield update.
- `BoltzmannMemory` in-memory store over injected embedding vectors (`write` / `read` / `energy`), calling the gate unchanged.
- **E1–E3** — exact-recall, β-sweep, and capacity/interference experiments with plots.

### Out of scope
- The gate itself (lives upstream in `confidence-gate`; imported, not rebuilt).
- E4 (the flag-vs-baseline proof) — owned upstream; referenced, not rebuilt.
- Not an ANN engine (retrieval is dense `Xᵀξ`, fine to ~10⁵ patterns); not an embedding trainer; not a RAG framework; not distributed.

### Stretch
- Persistence (save/load `X` + payloads).
- Dense / continuous-memory variants (Krotov–Hopfield; continuous-time memories).
- External guard hook: emit the gate's flag to a policy layer (low-confidence read → require human approval).
- Demo agent that answers from BAM and refuses / escalates when a read is ambiguous.

---

## 7. Evaluation plan

Experiments confirming the energy theory the flag rests on (each emits a portfolio figure). **E4 is upstream** in `confidence-gate` and is referenced here, not rebuilt.

- **E1 — Exact recall.** Store N well-separated patterns; query with each at high β. Expect top1 ≈ 1, entropy ≈ 0, `ambiguous=False`. Confirms the associative-memory regime.
- **E2 — β sweep.** Fix patterns; sweep β; plot entropy and top1 vs β. Visualizes the recall ↔ blend transition.
- **E3 — Interference / capacity.** Vary inter-pattern correlation and N; measure retrieval accuracy and ambiguous-rate; plot the phase boundary between clean recall and blended collapse. Validates the capacity story underpinning the flag.

Metrics: recall@1, ambiguous-rate, entropy–accuracy correlation.

---

## 8. Test contracts (TDD — written before implementation)

| # | Contract | Type |
|---|---|---|
| S1 | Energy is non-increasing under one `hopfield_update` step: `E(update(ξ)) ≤ E(ξ) + tol` | property |
| S2 | Querying a stored pattern (well-separated set, high β) returns it with top1 ≈ 1, low entropy, `ambiguous=False` | example |
| S3 | Increasing inter-pattern correlation monotonically raises the ambiguous-rate | statistical |
| S4 | `BoltzmannMemory.read` produces a `Confidence` identical to calling `retrieval_confidence` on the same scores (the store does not fork the gate's logic) | example |

**Mutation protocol (per project rules):** before sign-off, inject a deliberate fault per covered area — flip the energy sign in `hopfield_energy`, or break the `Xᵀξ` score assembly in the store. Confirm the targeted tests fail, restore, confirm green, and report which fault each test caught.

---

## 9. Build plan (reviewable chunks)

Prerequisite: `confidence-gate` chunks 1–2 complete (the gate exists and E4 has calibrated β / τ).

1. **Depend on the tool + `energy_core`.** Wire the dependency (add `confidence-gate @ git+https://github.com/DOWingard/confidence-gate` to `pyproject.toml`, then `pip install -e .`); implement `hopfield_energy`, `hopfield_update` reusing `boltzmann_weights` + S1. Commit.
2. **`BoltzmannMemory` store.** `write` / `read` / `energy` over injected vectors, calling the gate unchanged + S2, S4. Commit.
3. **E1–E3 experiments.** Exact-recall, β-sweep, capacity/phase-boundary plots + S3. Commit.
4. **(Stretch)** persistence, dense/continuous variants, external guard hook, demo agent.

Each chunk is independently reviewable; no chunk mixes the energy core with the store with the experiment harness.

---

## 10. Definition of Done

- [ ] Contracts S1–S4 pass; mutation protocol reported.
- [ ] E1–E3 reproduce from a single command; figures generated.
- [ ] `BoltzmannMemory` imports from `confidence_gate` unchanged and defaults β / τ to the E4-calibrated values.
- [ ] `energy_core` depends only on numpy + the tool's softmax; embedding backend injected; any API key env-only with fail-fast.
- [ ] README frames BAM as the energy showcase for the gate, links the upstream tool + its E4 result, and shows the E2 / E3 figures.

---

## 11. Failure-mode detection (the safety story, made physical)

The gate's flag is the deliverable; this store shows the energy state behind it. Concretely:

1. Two memories A, B sit close in embedding space (e.g. *"the deploy key rotated on Tuesday"* vs *"the API key rotated on Tuesday"*).
2. A query near their midpoint produces `p` with mass split across A and B → high entropy, low top1, and a readout `X·p` that matches neither — a metastable basin of the energy function.
3. `read()` returns `confidence.ambiguous = True`.
4. The agent (or an external guard) treats it as **low-trust**: refuse, ask, or retrieve more context — instead of confabulating over a memory that doesn't exist.

E1–E3 exhibit this transition and quantify where it happens; the gate (upstream) is what an agent acts on.

---

## 12. Portfolio signal

Demonstrates that the author:
- understands the **full energy model under attention / retrieval** (Boltzmann distribution, energy minimization, modern-Hopfield capacity), not just `pip install faiss`;
- can reason about **why RAG retrieves garbage** (low β, anisotropy, capacity overload) in energy terms, and exhibit the phase boundary empirically;
- **practices clean decomposition** — the shipped trust signal lives in its own proven, installable tool; this repo is the showcase that contextualizes it, depending on it rather than duplicating it.

---

## 13. Open decisions (resolve before implementation plan)

1. **Tool dependency mode** — resolved: depend on the published `confidence-gate` from GitHub (`confidence-gate @ git+https://github.com/DOWingard/confidence-gate`) so BAM stays self-contained with no sibling-path coupling; move to a PyPI version pin once `confidence-gate` is published there.
2. **Default embedding backend** — injected-only for the store; `sentence-transformers` (no key) as an optional extra used by E1–E3.
3. **Thresholds** — inherited from E4's calibration; not re-tuned here unless an experiment demands it.

---

## 14. References

Verified via live search (June 2026):
- *Modern Methods in Associative Memory* (2025 review) — arXiv:2507.06211
- *Hopfield–Fenchel–Young Networks: A Unified Framework for Associative Memory Retrieval* (2025) — arXiv:2411.08590
- *Modern Hopfield Networks with Continuous-Time Memories* (2025) — arXiv:2502.10122

Canonical foundations (well-known; verify ID before formal citation):
- Ramsauer et al., *Hopfield Networks Is All You Need* (2020 / ICLR 2021).
- Krotov & Hopfield, *Dense Associative Memory for Pattern Recognition* (2016).
