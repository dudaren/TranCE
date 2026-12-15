"""Load MUSAE Twitch regional graphs from the SNAP CSV/json dump.

The PyG auto-download URL (graphmining.ai) returns HTTP 404 for PyG 2.3.x, so we
read the SNAP `twitch.zip` contents staged under
`data/twitch_raw/twitch/<NAME>/` instead (musae_<NAME>_edges.csv,
musae_<NAME>_target.csv, musae_<NAME>(_features).json).

Node features are a bag-of-words over a vocabulary that is SHARED across all
regions. We map them to a FEAT_DIM-dim covariate Z with ONE fixed, seeded
Gaussian random projection that is identical for every region, so source and
target covariates live in the SAME space (required for the selection propensity
pi_S and the transport estimand). Cross-region distribution shift -- the signal
the transport problem is about -- is preserved because the underlying per-region
feature distributions differ. Outcomes are simulated downstream
(src.data.simulate_outcomes), so the exact projection only needs to be a
reproducible, aligned, informative covariate map (it is).

Returns the same dict contract as src.data.load_twitch / make_sbm_graph:
    {"Z": [n, FEAT_DIM] float, "edge_index": [2, 2|E|] long, "n": int, "name": str}
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

RAW_ROOT = os.path.join(os.path.dirname(__file__), os.pardir, "data", "twitch_raw", "twitch")
VOCAB = 3170          # max MUSAE feature id (+1); shared across all regions
FEAT_DIM = 50         # projected covariate dimension (paper: project to 50)
PROJ_SEED = 20260611  # fixed -> reproducible, region-independent projection
TWITCH_LANGS = ("DE", "ENGB", "ES", "FR", "PTBR", "RU")


def _features_path(root: str, name: str) -> str:
    for cand in (f"musae_{name}_features.json", f"musae_{name}.json"):
        p = os.path.join(root, name, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no features json for {name} under {root}")


def _projection() -> np.ndarray:
    """One fixed VOCAB x FEAT_DIM Gaussian projection, identical for every
    region (Johnson-Lindenstrauss style), so all regions share a covariate
    space."""
    rng = np.random.default_rng(PROJ_SEED)
    return (rng.standard_normal((VOCAB, FEAT_DIM)) / np.sqrt(FEAT_DIM)).astype(np.float32)


def load_twitch_csv(name: str, root: str = RAW_ROOT) -> dict:
    if name not in TWITCH_LANGS:
        raise ValueError(f"name must be one of {TWITCH_LANGS}, got {name!r}")
    root = os.path.abspath(root)

    edges = np.loadtxt(os.path.join(root, name, f"musae_{name}_edges.csv"),
                       delimiter=",", skiprows=1, dtype=np.int64)         # [|E|, 2]
    feats = json.load(open(_features_path(root, name)))
    n = max(int(edges.max()) + 1, max(int(k) for k in feats) + 1)

    # bag-of-words presence matrix -> shared-space projection
    X = np.zeros((n, VOCAB), dtype=np.float32)
    for k, idxs in feats.items():
        i = int(k)
        for j in idxs:
            if 0 <= j < VOCAB:
                X[i, j] = 1.0                                             # presence, not count
    Z = torch.from_numpy(X @ _projection())                              # [n, FEAT_DIM]

    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])                      # symmetrize
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0)).long()
    return {"Z": Z, "edge_index": edge_index, "n": int(n), "name": name}


if __name__ == "__main__":  # quick standalone check (gate-safe; separate process)
    import sys
    a = load_twitch_csv(sys.argv[1] if len(sys.argv) > 1 else "DE")
    b = load_twitch_csv(sys.argv[2] if len(sys.argv) > 2 else "ES")
    print(f"{a['name']}: n={a['n']} Z={tuple(a['Z'].shape)} E={a['edge_index'].shape[1]} "
          f"Z0mean={float(a['Z'][:,0].mean()):+.3f}")
    print(f"{b['name']}: n={b['n']} Z={tuple(b['Z'].shape)} E={b['edge_index'].shape[1]} "
          f"Z0mean={float(b['Z'][:,0].mean()):+.3f}")
    shift = float((a['Z'].mean(0) - b['Z'].mean(0)).abs().mean())
    print(f"cross-region mean |shift| per dim: {shift:.4f}  (should be > 0 -> transport signal)")
