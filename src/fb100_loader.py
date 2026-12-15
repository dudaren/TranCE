"""Load Facebook-100 (FB100) school graphs from the .mat dumps.

Source: CUAI Non-Homophily-Large-Scale repo (the FB100 graph-OOD protocol used
by Sui et al. 2024). Each <School>.mat holds a sparse adjacency `A` and
`local_info` [n, 7] = (student/faculty status, gender, major, second major,
dorm, graduation year, high school).

Only status, gender and graduation year are COMPARABLE across schools, so we
encode just those into a FIXED-width vector and map it to a FEAT_DIM covariate Z
with ONE fixed, seeded Gaussian random projection identical for every school, so
source and target covariates live in the SAME space (required for pi_S and the
transport estimand). School-specific IDs (major, dorm, high school) are dropped
because their codes are not aligned across schools. Outcomes are simulated
downstream (src.data.simulate_outcomes), so the projection only needs to be a
reproducible, aligned, informative covariate map.

Returns the same dict contract as twitch_loader.load_twitch_csv:
    {"Z": [n, FEAT_DIM] float, "edge_index": [2, 2|E|] long, "n": int, "name": str}
"""
from __future__ import annotations

import os
import numpy as np
import torch

RAW_ROOT = os.path.join(os.path.dirname(__file__), os.pardir, "data", "fb100")
FEAT_DIM = 50
PROJ_SEED = 20260628          # fixed -> reproducible, school-independent projection
# fixed encoding widths (shared across schools)
N_STATUS, N_GENDER, N_YEAR = 6, 3, 16
ENC_DIM = N_STATUS + N_GENDER + N_YEAR     # 25

# FB100 schools available in the CUAI Non-Homophily repo. Source Cornell5,
# targets Amherst41 / Reed98 / Johns Hopkins55 (varied scale, real cross-school
# shift), mirroring the one-source three-target Twitch setup.
FB100_SCHOOLS = ("Amherst41", "Cornell5", "Johns Hopkins55", "Reed98")


def _projection() -> np.ndarray:
    rng = np.random.default_rng(PROJ_SEED)
    return (rng.standard_normal((ENC_DIM, FEAT_DIM)) / np.sqrt(FEAT_DIM)).astype(np.float32)


def _onehot(vals: np.ndarray, K: int) -> np.ndarray:
    oh = np.zeros((len(vals), K), dtype=np.float32)
    idx = np.clip(vals, 0, K - 1)
    oh[np.arange(len(vals)), idx] = 1.0
    return oh


def load_fb100(name: str, root: str = RAW_ROOT) -> dict:
    import scipy.io as sio
    root = os.path.abspath(root)
    path = os.path.join(root, f"{name}.mat")
    if not os.path.exists(path):
        raise FileNotFoundError(f"FB100 .mat not found: {path}")
    m = sio.loadmat(path)
    A = m["A"].tocoo()
    n = int(A.shape[0])
    edge_index = torch.from_numpy(np.stack([A.row, A.col], axis=0)).long()  # A is symmetric

    li = m["local_info"].astype(np.int64)
    status = li[:, 0]                                   # 1..5 (0 = missing)
    gender = li[:, 1]                                   # 0,1,2
    year = li[:, 5]                                     # 0 = missing, else ~2004-2010
    yb = np.where(year == 0, 0, np.clip(year - 1999, 0, N_YEAR - 1))
    X = np.concatenate([_onehot(status, N_STATUS),
                        _onehot(gender, N_GENDER),
                        _onehot(yb, N_YEAR)], axis=1)   # [n, ENC_DIM]
    Z = torch.from_numpy(X @ _projection())            # [n, FEAT_DIM]
    return {"Z": Z, "edge_index": edge_index, "n": n, "name": name}


if __name__ == "__main__":
    import sys
    a = load_fb100(sys.argv[1] if len(sys.argv) > 1 else "Amherst41")
    print(a["name"], "Z", tuple(a["Z"].shape), "n", a["n"], "E", a["edge_index"].shape[1])
