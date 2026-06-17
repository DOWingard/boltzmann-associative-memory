"""A narrated end-to-end walkthrough of BoltzmannMemory on an agent's operational memory.

Run it:

    python examples/agent_memory.py

The store holds four near-duplicate "<X> key rotated Tuesday" facts (the overlapping-memory
failure mode) plus three well-separated facts. The walkthrough shows a crisp recall, the
near-duplicate cluster getting flagged as untrustworthy, and energy-based completion of a
noisy query. The vectors are built with numpy so the script is self-contained; in practice
they come from your embedding model (sentence-transformers, an API, ...).
"""

import numpy as np

from bam import BoltzmannMemory, hopfield_update

FACTS = {
    "deploy": "the deploy key was rotated on Tuesday",
    "api": "the API key was rotated on Tuesday",
    "signing": "the signing key was rotated on Tuesday",
    "ssh": "the SSH key was rotated on Tuesday",
    "staging-db": "the staging database lives in us-west-2",
    "ci-runners": "the CI pipeline runs on self-hosted runners",
    "oncall": "the on-call rotation changes every Monday",
}
KEYS = ["deploy", "api", "signing", "ssh"]  # the near-duplicate cluster
DIM = 128


def unit(v):
    return v / np.linalg.norm(v)


def at_cosine(target, cos, seed):
    """A unit query at exactly cosine ``cos`` to unit ``target`` (orthogonal noise from seed)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=target.size)
    e = unit(e - (e @ target) * target)
    return cos * target + np.sqrt(1.0 - cos**2) * e


def build_embeddings(seed=42):
    """Synthetic stand-ins for real embeddings: the four key facts cluster tightly around one
    shared direction; the other three are well separated."""
    rng = np.random.default_rng(seed)
    topic = unit(rng.normal(size=DIM))
    emb = {name: unit(topic + 0.04 * rng.normal(size=DIM)) for name in KEYS}
    for name in ("staging-db", "ci-runners", "oncall"):
        emb[name] = unit(rng.normal(size=DIM))
    return emb


def main():
    emb = build_embeddings()

    print("=== store 7 operational facts ===")
    mem = BoltzmannMemory(dim=DIM)  # beta=8, tau=0.5 imported from confidence-gate
    for name, text in FACTS.items():
        print(f"  {mem.write(emb[name], {'id': name, 'text': text})}: {text}")
    print(f"  -> {len(mem)} memories stored\n")

    print("=== crisp recall: a well-separated query ===")
    res = mem.read(at_cosine(emb["staging-db"], 0.8, seed=1), k=3)
    print("  query ~ 'where does staging live?'")
    print(f"  top hit   : {res.items[0]['text']}")
    print(f"  confidence: ambiguous={res.confidence.ambiguous}  "
          f"top1={res.confidence.top1:.2f}  entropy={res.confidence.norm_entropy:.2f}")
    print("  -> trust it: a single clear memory\n")

    print("=== the failure mode: a query that blends near-duplicates ===")
    res = mem.read(unit(sum(emb[name] for name in KEYS)), k=4)
    print("  query ~ 'which key rotated Tuesday?'")
    print(f"  top hits  : {[it['id'] for it in res.items]}")
    print(f"  confidence: ambiguous={res.confidence.ambiguous}  "
          f"top1={res.confidence.top1:.2f}  entropy={res.confidence.norm_entropy:.2f}")
    print(f"  -> do NOT trust a single pick: the read blends {len(KEYS)} near-duplicate memories.")
    print("     an agent should refuse, ask which key, or retrieve more context.\n")

    print("=== energy-based completion: clean up a noisy query ===")
    target = emb["ci-runners"]
    noisy = at_cosine(target, 0.6, seed=2)
    X = np.stack([emb[name] for name in FACTS], axis=1)  # d x N, columns are the patterns
    completed = unit(hopfield_update(noisy, X, beta=8.0))
    print(f"  noisy query, cosine to the true fact : {float(noisy @ target):.2f}")
    print(f"  after one Hopfield update step       : {float(completed @ target):.2f}  "
          "(snapped to the attractor)")


if __name__ == "__main__":
    main()
