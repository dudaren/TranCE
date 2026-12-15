"""Reproducibility helpers.

`seed_everything` fixes every RNG the pipeline touches (Python / NumPy /
torch / CUDA) and forces deterministic cuDNN, so a given seed yields
bit-identical graphs, simulations, and nuisance fits across runs and
across machines.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed all RNGs and force deterministic kernels.

    Note: PYTHONHASHSEED only affects *child* processes (the salt is
    read at interpreter start). The pipeline therefore must not depend
    on `hash()` of any object for reproducibility; we set it here only
    so spawned subprocesses inherit a fixed salt.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Pin to a single CPU thread: (a) bit-reproducible reductions, and
    # (b) avoids thread oversubscription on a shared, heavily-loaded host
    # (full-batch MLPs are faster single-threaded here than contending for
    # cores). GPU compute is unaffected.
    torch.set_num_threads(1)
