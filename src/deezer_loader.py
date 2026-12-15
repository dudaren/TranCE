"""Load the GEMSEC Deezer HR/HU/RO friendship networks (Rozemberczki et al.).

Source: SNAP gemsec_deezer_dataset (three separate country friendship graphs,
Croatia / Hungary / Romania). Each country has ``<C>_edges.csv`` (undirected edge
list) and ``<C>_genres.json`` ({node_id: [liked music genres]}).

Music-genre likes are encoded as a multi-hot vector over the GLOBAL genre
vocabulary (union across the three countries), then mapped to a FEAT_DIM covariate
Z with ONE fixed, seeded Gaussian random projection identical for every country,
so source and target covariates live in the SAME space (required for pi_S and the
transport estimand). Treatment and outcomes are simulated downstream
(src.data.simulate_outcomes); the projection only needs a reproducible,
country-independent, informative covariate map. This mirrors the Twitch MUSAE
setup (one social-network family, several regions as separate domains).

Returns the same dict contract as fb100_loader.load_fb100:
    {"Z": [n, FEAT_DIM] float, "edge_index": [2, 2|E|] long, "n": int, "name": str}
"""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
import torch

_ROOT = os.path.join(os.path.dirname(__file__), os.pardir,
                     "data", "deezer", "deezer_clean_data")
FEAT_DIM = 50
PROJ_SEED = 20260709          # fixed -> reproducible, country-independent projection

DEEZER_COUNTRIES = ("deezer_HR", "deezer_HU", "deezer_RO")

_ENC = None      # lazily-built {"genres": [...], "proj": [G, FEAT_DIM]}


def _build_encoder():
    global _ENC
    if _ENC is not None:
        return _ENC
    vocab = set()
    for c in ("HR", "HU", "RO"):
        with open(os.path.join(_ROOT, f"{c}_genres.json")) as f:
            for gl in json.load(f).values():
                vocab.update(gl)
    genres = sorted(vocab)
    proj = (np.random.default_rng(PROJ_SEED)
            .standard_normal((len(genres), FEAT_DIM)) / np.sqrt(FEAT_DIM)).astype(np.float32)
    _ENC = {"genres": genres, "gmap": {g: i for i, g in enumerate(genres)}, "proj": proj}
    return _ENC


def load_deezer(name: str, root: str = _ROOT) -> dict:
    if name not in DEEZER_COUNTRIES:
        raise ValueError(f"deezer domain must be one of {DEEZER_COUNTRIES}, got {name!r}")
    c = name.split("_")[1]                                           # HR / HU / RO
    edges = pd.read_csv(os.path.join(root, f"{c}_edges.csv")).to_numpy(dtype=np.int64)
    n = int(edges.max()) + 1
    both = np.concatenate([edges, edges[:, ::-1]], axis=0)          # undirected -> both dirs
    edge_index = torch.from_numpy(both.T).long()

    enc = _build_encoder()
    with open(os.path.join(root, f"{c}_genres.json")) as f:
        genres = json.load(f)
    X = np.zeros((n, len(enc["genres"])), dtype=np.float32)
    for k, gl in genres.items():
        i = int(k)
        if 0 <= i < n:
            for g in gl:
                j = enc["gmap"].get(g)
                if j is not None:
                    X[i, j] = 1.0
    Z = torch.from_numpy(X @ enc["proj"])                          # [n, FEAT_DIM]
    return {"Z": Z, "edge_index": edge_index, "n": n, "name": name}


if __name__ == "__main__":
    import sys
    for nm in (sys.argv[1:] or list(DEEZER_COUNTRIES)):
        d = load_deezer(nm)
        e = d["edge_index"].shape[1]
        print(f"{nm:10s} n={d['n']:6d}  E/2={e//2:7d}  mean_deg={e/d['n']:.1f}  Z{tuple(d['Z'].shape)}")
