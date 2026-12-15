"""Load the Banerjee et al. (2013) Indian-village microfinance networks.

Source: the "Diffusion of Microfinance" replication package (datav4.0) from
M. O. Jackson's page / Harvard Dataverse (hdl:1902.1/21538). Each village has a
household-level social network built from the UNION of all 12 surveyed relations
(``adj_allVillageRelationships_HH_vilno_<v>.csv``, an N x N 0/1 symmetric matrix)
plus household covariates (``household_characteristics.dta``).

Only village-comparable household covariates are encoded (religion, roof type,
rooms, beds, electricity, latrine, own/rent, leader) into a FIXED-width vector,
then mapped to a FEAT_DIM covariate Z with ONE fixed, seeded Gaussian random
projection identical for every village, so source and target covariates live in
the SAME space (required for pi_S and the transport estimand). Treatment and
outcomes are simulated downstream (src.data.simulate_outcomes); the projection
only needs to be a reproducible, village-independent, informative covariate map.

Returns the same dict contract as fb100_loader.load_fb100:
    {"Z": [n, FEAT_DIM] float, "edge_index": [2, 2|E|] long, "n": int, "name": str}
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch

_ROOT = os.path.join(os.path.dirname(__file__), os.pardir,
                     "data", "microfinance", "datav4.0", "Data")
ADJ_DIR = os.path.join(_ROOT, "1. Network Data", "Adjacency Matrices")
HH_DTA = os.path.join(_ROOT, "2. Demographics and Outcomes",
                      "household_characteristics.dta")

FEAT_DIM = 50
PROJ_SEED = 20260709          # fixed -> reproducible, village-independent projection

# villages present in datav4.0 (1..77 with 13 and 22 absent) -> names "mfvil_<v>"
MF_VILLAGES = tuple(f"mfvil_{v}" for v in range(1, 78) if v not in (13, 22))

# categorical covariate columns (global category set -> aligned codes across villages)
_CAT_COLS = ["hohreligion", "latrine", "ownrent"]
_NUM_ONEHOT = {"room_no": 8, "bed_no": 6}
_BIN_COLS = ["rooftype1", "rooftype2", "rooftype3", "rooftype4", "rooftype5", "leader"]

_ENC = None      # lazily-built global encoder (category tables + ENC_DIM)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in _CAT_COLS:
        df[c] = df[c].astype(str).str.strip().str.upper().replace({"NAN": "NA", "NONE": "NA", "": "NA"})
    df["elec"] = (df["electricity"].astype(str).str.strip().str.upper() == "YES").astype(np.int64)
    for c in list(_BIN_COLS) + ["room_no", "bed_no"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int64)
    return df


def _build_encoder():
    global _ENC
    if _ENC is not None:
        return _ENC
    hh = _clean(pd.read_stata(HH_DTA))
    cats = {c: sorted(hh[c].unique().tolist()) for c in _CAT_COLS}   # fixed global order
    dim = (sum(len(cats[c]) for c in _CAT_COLS)
           + sum(_NUM_ONEHOT.values()) + len(_BIN_COLS) + 1)         # +1 for elec
    _ENC = {"cats": cats, "dim": int(dim), "proj":
            (np.random.default_rng(PROJ_SEED)
             .standard_normal((int(dim), FEAT_DIM)) / np.sqrt(FEAT_DIM)).astype(np.float32)}
    return _ENC


def _onehot(codes: np.ndarray, K: int) -> np.ndarray:
    oh = np.zeros((len(codes), K), dtype=np.float32)
    idx = np.clip(codes, 0, K - 1)
    oh[np.arange(len(codes)), idx] = 1.0
    return oh


def _encode(df: pd.DataFrame, enc) -> np.ndarray:
    parts = []
    for c in _CAT_COLS:
        table = {v: i for i, v in enumerate(enc["cats"][c])}
        codes = df[c].map(lambda v: table.get(v, 0)).to_numpy()
        parts.append(_onehot(codes, len(enc["cats"][c])))
    for c, K in _NUM_ONEHOT.items():
        parts.append(_onehot(df[c].to_numpy(), K))
    parts.append(df[_BIN_COLS].to_numpy(dtype=np.float32))
    parts.append(df["elec"].to_numpy(dtype=np.float32)[:, None])
    return np.concatenate(parts, axis=1)                             # [n, ENC_DIM]


def load_microfinance(name: str, root: str = ADJ_DIR) -> dict:
    if not name.startswith("mfvil_"):
        raise ValueError(f"microfinance domain must be 'mfvil_<v>', got {name!r}")
    v = int(name.split("_")[1])
    apath = os.path.join(root, f"adj_allVillageRelationships_HH_vilno_{v}.csv")
    if not os.path.exists(apath):
        raise FileNotFoundError(f"village adjacency not found: {apath}")
    A = np.loadtxt(apath, delimiter=",", dtype=np.float32)
    A = ((A + A.T) > 0).astype(np.int8)                              # symmetrise
    np.fill_diagonal(A, 0)
    n = int(A.shape[0])
    r, c = np.nonzero(A)                                             # both directions
    edge_index = torch.from_numpy(np.stack([r, c], axis=0)).long()

    enc = _build_encoder()
    hh = _clean(pd.read_stata(HH_DTA))
    hh = hh[hh["village"] == v].sort_values("adjmatrix_key")
    # align to adjacency rows 1..n via adjmatrix_key; fill any missing row with zeros
    X = np.zeros((n, enc["dim"]), dtype=np.float32)
    key = hh["adjmatrix_key"].to_numpy().astype(int) - 1            # 0-indexed row
    valid = (key >= 0) & (key < n)
    Xe = _encode(hh, enc)
    X[key[valid]] = Xe[valid]
    Z = torch.from_numpy(X @ enc["proj"])                           # [n, FEAT_DIM]
    return {"Z": Z, "edge_index": edge_index, "n": n, "name": name}


if __name__ == "__main__":
    import sys
    degs, ns = [], []
    names = sys.argv[1:] or ["mfvil_1", "mfvil_2", "mfvil_10", "mfvil_59", "mfvil_77"]
    for nm in names:
        d = load_microfinance(nm)
        e = d["edge_index"].shape[1]
        print(f"{nm:10s} n={d['n']:4d}  E/2={e//2:5d}  mean_deg={e/d['n']:.1f}  Z{tuple(d['Z'].shape)}")
