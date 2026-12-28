"""Run a two-fold check on a synthetic ring graph."""
import math

import torch

from trance import gnn_crossfit_transport


def main():
    torch.set_num_threads(1)
    node = torch.arange(12)
    edge = torch.stack((node, node.roll(1)))
    edges = torch.cat((edge, edge.flip(0)), dim=1)
    z = torch.randn(12, 3, generator=torch.Generator().manual_seed(7))
    t = torch.tensor([0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0], dtype=torch.float32)
    e = (t.roll(1) + t.roll(-1)).long()
    pi = torch.tensor([0.25, 0.5, 0.25]).repeat(12, 1)
    source = dict(Z=z, w=z, edge_index=edges, T=t, E=e, Y=z[:, 0] + t + e, pi_E=pi)
    target = dict(Z=z + 0.1, w=z + 0.1, edge_index=edges, E=e)
    result = gnn_crossfit_transport(
        source, target, n_folds=2, gnn_epochs=2, pi_s_epochs=2, hidden=8
    )
    for effect in ("dir", "spill", "total"):
        assert math.isfinite(result[f"tau_{effect}_snshr"])
    print("PASS")


if __name__ == "__main__":
    main()
