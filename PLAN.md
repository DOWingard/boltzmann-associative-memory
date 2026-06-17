# BAM — End-to-End Build Plan

Implementation plan for `OBJECTIVE.md`, with the `/software-design-review` verdicts folded
in. Test-driven, chunked, MVP. The dependency `confidence-gate` is already built and
published (`github.com/DOWingard/confidence-gate`); this plan builds only BAM.

**Both `OBJECTIVE.md` and this `PLAN.md` are ephemeral and are deleted in the final step,
once the README has absorbed the durable design context and the Definition of Done is met.**

---

## 0. Design decisions locked by the review

These resolve the open points before any code is written (per the mandatory planning rule).

1. **Reuse, don't reimplement.** `energy_core` imports `boltzmann_weights` from
   `confidence_gate` for the softmax; `memory` imports `retrieval_confidence`, `Confidence`,
   and the calibration constants.
2. **Defaults are imported, never copied.** `BoltzmannMemory` defaults
   `beta=DEFAULT_BETA`, `tau_entropy=DEFAULT_TAU_ENTROPY`, `tau_top1=DEFAULT_TAU_TOP1`
   imported from `confidence_gate` — single source of truth, no calibration drift.
3. **Energy definition lives in exactly one place** (`energy_core.hopfield_energy`). The
   store does not restate the energy formula. The trivial `s = X·ξ` matmul may be computed
   in both the store and `energy_core` — that is stable, trivial math, not a design decision
   worth a wider surface to DRY.
4. **Readout reuses the gate's `p`.** `read()` computes `s = X·ξ` once, calls the gate, and
   forms `readout = X · conf.p` from the distribution the gate already returned — no second
   softmax.
5. **Store representation:** a Python list of ℓ2-normalized row vectors + a parallel payload
   list; `X` is `np.stack`ed at read time. (The read is already O(N·d); the stack adds no
   asymptotic cost. No grown-ndarray bookkeeping at MVP scale, N ≤ 1e5.)
6. **Errors enforced at BAM's boundary, or defined out of existence:**
   - empty-store `read`/`energy` → BAM-level `ValueError` *before* calling the gate (the
     gate's internal "non-empty scores" message must not leak through BAM's API);
   - vector of wrong length → `ValueError` (expected `dim`, got …);
   - zero vector with `normalize=True` → `ValueError` (no direction; never emit NaNs);
   - `k > N` in `read` → **clamp** to `N` (no error).
7. **Lean result.** `RetrievalResult(items, confidence, energy)`. The blended `readout`
   vector is *not* a result field (agents don't consume it); experiments obtain it via
   `energy_core.hopfield_update`.
8. **Multiplicity coherence.** The narrative and E3 foreground the **tail-multiplicity**
   regime (several near-degenerate competitors), matching confidence-gate's E4 proof. The
   2-way midpoint appears only as a labeled didactic minimal example; the README cross-links
   upstream E4 for the quantitative flag-vs-gap edge. BAM does **not** re-prove flag-vs-gap.
9. **Experiments run on constructed `X`.** E2/E3 operate directly on seeded synthetic
   pattern matrices (free to sweep β and N); the stateful store is exercised by E1 and the
   S2/S4/S5 tests. Keeps experiments flexible without contorting the store's
   fixed-β-at-construction design.

---

## 1. Target layout

```
boltzmann-associative-memory/
  bam/
    __init__.py        # re-export public API: BoltzmannMemory, RetrievalResult, energy fns
    energy_core.py     # pure numpy: hopfield_energy, hopfield_update (reuses confidence_gate softmax)
    memory.py          # BoltzmannMemory, RetrievalResult
  experiments/
    __init__.py
    __main__.py        # `python -m experiments` runs E1–E3, writes assets/*.png
    common.py          # seeded synthetic-pattern construction (shared by E1–E3 + tests)
    e1_exact_recall.py
    e2_beta_sweep.py
    e3_multiplicity.py # capacity / interference in the multiplicity regime
  tests/
    test_energy_core.py   # S1
    test_memory.py        # S2, S4
    test_experiments.py   # S3
  assets/                 # e1.png, e2.png, e3.png (generated)
  pyproject.toml
  README.md               # durable instruction layer (written in chunk 4)
  .gitignore
  LICENSE
```

Mirrors confidence-gate's conventions: hatchling build, `[experiments]`/`[test]` optional
extras, single-command reproduction (`python -m experiments`, cf. `python -m
confidence_gate.eval.e4`), figures under `assets/`.

---

## 2. Public API (exact signatures)

```python
# bam/energy_core.py — pure numpy; reuses confidence_gate.boltzmann_weights.
def hopfield_energy(query: np.ndarray, X: np.ndarray, beta: float) -> float:
    """E(ξ) = −lse(β, s) + ½‖ξ‖² + const,  s = Xᵀξ,  const = β⁻¹·log N + ½·max_i‖x_i‖².
    X is d×N (columns are stored patterns). Pure; no I/O."""

def hopfield_update(query: np.ndarray, X: np.ndarray, beta: float) -> np.ndarray:
    """One modern-Hopfield step: X · softmax(β·Xᵀξ) — the energy-minimizing readout."""

# bam/memory.py
@dataclass(frozen=True)
class RetrievalResult:
    items: list[Any]          # top-k payloads, ordered by Boltzmann weight (desc)
    confidence: Confidence    # the exact object returned by confidence_gate.retrieval_confidence
    energy: float             # E(ξ) via energy_core.hopfield_energy

class BoltzmannMemory:
    def __init__(self, dim: int,
                 beta: float = DEFAULT_BETA,
                 normalize: bool = True,
                 tau_entropy: float = DEFAULT_TAU_ENTROPY,
                 tau_top1: float = DEFAULT_TAU_TOP1) -> None: ...
    def write(self, vector: np.ndarray, payload: Any) -> str: ...   # returns memory id "mem-<n>"
    def read(self, query: np.ndarray, k: int = 5) -> RetrievalResult: ...
    def energy(self, query: np.ndarray) -> float: ...
    def __len__(self) -> int: ...
```

`read` algorithm (single score pass, gate reused):
```
ξ = _as_unit_vector(query)               # validate len==dim; ℓ2-normalize if normalize
if len(self) == 0: raise ValueError(...)  # BAM-level, before the gate
X = np.stack(self._vectors, axis=1)       # d×N
s = X.T @ ξ                               # N scores
conf = retrieval_confidence(s, self.beta, self.tau_entropy, self.tau_top1)
order = np.argsort(-conf.p)[: min(k, len(self))]
items = [self._payloads[i] for i in order]
energy = hopfield_energy(ξ, X, self.beta)
return RetrievalResult(items, conf, energy)
```

---

## 3. Test contracts (TDD — written before each implementation chunk)

| # | Contract | Type | Lives in |
|---|---|---|---|
| S1 | `hopfield_energy(hopfield_update(ξ,X,β),X,β) ≤ hopfield_energy(ξ,X,β) + tol` for random ℓ2-normalized `X`, `ξ`, `β>0` | property (hypothesis) | test_energy_core |
| S2 | Well-separated patterns, high β: querying a stored pattern returns it first with `top1≈1`, low `norm_entropy`, `ambiguous=False` | example (seeded) | test_memory |
| S3 | Raising the **number of near-degenerate competitors** (multiplicity) monotonically raises the ambiguous-rate | statistical (seeded) | test_experiments |
| S4 | `BoltzmannMemory.read(q).confidence == retrieval_confidence(Xᵀξ, β, τ…)` — the store does not fork the gate's logic | example (seeded) | test_memory |
| S5 | Boundary contracts: empty-store read→ValueError; wrong-length vector→ValueError; zero vector + normalize→ValueError; `k>N`→clamped (no error) | example | test_memory |

S5 is added by the review (enforces decision §0.6). Seeds via `np.random.default_rng(seed)`;
property inputs via hypothesis, mirroring confidence-gate.

---

## 4. Build chunks (each: write tests → implement → run → mutation-check → commit)

Prereqs: Python 3.11+, a fresh `.venv`, `git init` (BAM is not yet a repo). Commit messages
mirror upstream (`chunk N: …`).

**Chunk 0 — scaffold.** `pyproject.toml` (deps: `confidence-gate @
git+https://github.com/DOWingard/confidence-gate`, `numpy>=1.24`; extras `[experiments]` =
matplotlib, `[test]` = pytest+hypothesis), `.gitignore`, `LICENSE`, empty packages,
`.venv` + editable install resolving the GitHub dependency. Verify `import confidence_gate`
works. `git init` + commit.

**Chunk 1 — `energy_core` + S1.** Write S1 (property). Implement `hopfield_energy`,
`hopfield_update` reusing `confidence_gate.boltzmann_weights`. Green → commit.

**Chunk 2 — `BoltzmannMemory` + S2, S4, S5.** Write the three tests. Implement the store per
§2 (validators, list storage, gate reuse, lean result). Green → commit.

**Chunk 3 — experiments E1–E3 + S3.** `experiments/common.py` (seeded patterns; a
`correlation`/`n_competitors` knob for the multiplicity regime). E1 exact recall (store), E2
β-sweep (entropy & top1 vs β, on constructed X), E3 multiplicity phase boundary
(ambiguous-rate vs #competitors and N). `python -m experiments` writes `assets/e1–e3.png`.
Write S3 against `common.py`. Green + figures reproduce → commit.

**Chunk 4 — README (the durable instruction layer).** Author `README.md` absorbing the
non-ephemeral design context from OBJECTIVE.md: the dependency relationship and why BAM
imports rather than reimplements; the energy model (§3 math); the multiplicity-coherence
note with a link to upstream E4; install + `python -m experiments`; the E2/E3 figures. This
must exist **before** the cleanup step so deleting OBJECTIVE.md leaves no instruction gap.
Commit.

---

## 5. Mutation protocol (per project rules — run before sign-off)

| Fault injected | Expected catch |
|---|---|
| Flip the energy sign in `hopfield_energy` (`+lse` instead of `−lse`) | S1 fails (descent violated) |
| Break score assembly in `read` (`X @ ξ` transposed wrong / wrong axis) | S2, S4 fail |
| Bypass the gate in `read` (recompute a divergent flag inline) | S4 fails |
| Remove the empty-store guard | S5 fails (gate's leaked message instead of BAM's) |
| Drop the correlation/competitor coupling in `common.py` | S3 fails |

Report which fault each test caught; restore; confirm green.

---

## 6. Definition of Done (gates the cleanup step)

- [ ] S1–S5 pass; mutation protocol reported.
- [ ] `python -m experiments` reproduces E1–E3 from one command; `assets/e1–e3.png` regenerate.
- [ ] `BoltzmannMemory` imports `confidence_gate` defaults unchanged; never copies `8.0/0.5`.
- [ ] `energy_core` depends only on numpy + the gate's softmax; no I/O.
- [ ] Boundary errors enforced at BAM's API (S5); no gate-internal message leaks.
- [ ] Narrative/E3 in the multiplicity regime; 2-way only as labeled didactic example.
- [ ] **README is complete and stands alone as the instruction layer.**

---

## 7. Cleanup (final step — only after §6 is fully met)

1. Confirm the README carries every durable fact from OBJECTIVE.md (nothing load-bearing is
   lost on deletion).
2. Delete `OBJECTIVE.md` and `PLAN.md`.
3. Commit (`chunk 5: finalize README, remove ephemeral planning artifacts`).

This mirrors confidence-gate, where the objective was removed post-build and the README is
the surviving source of truth.
```
