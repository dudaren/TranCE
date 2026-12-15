"""Global determinism controls for the GNN estimator experiments.

The DGP (numpy) is already seeded. The GNN nuisance training was only partly
seeded (weight init via torch.manual_seed), so CUDA scatter/atomic reductions in
message passing left run-to-run noise of ~1e-2 in the effect biases. This module
locks the global switches so repeated runs of the same (config, seed) reproduce.

CUBLAS_WORKSPACE_CONFIG must be set BEFORE the CUDA context is created, so the
run scripts also export it in the shell; the setdefault here is a backstop.
"""
from __future__ import annotations
import os
import random

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_APPLIED = False


def set_global_determinism():
    """Idempotent: flip cuDNN and the deterministic-algorithm switch once."""
    global _APPLIED
    if _APPLIED:
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:                      # older torch without warn_only
        torch.use_deterministic_algorithms(True)
    _APPLIED = True


def seed_everything(seed: int):
    """Seed every RNG a run touches, including the CUDA generators.

    numpy rejects seeds outside [0, 2**32-1]; derived seeds (e.g. the
    bootstrap's seed*1000+fold inside the cross-fit) can exceed that, so we
    reduce mod 2**32 first. Identical for every in-range seed."""
    seed = int(seed) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
