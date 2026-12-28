# TranCE

Core implementation of **Transportable Causal Effect Estimation across Networks under Interference** (AAAI 2027).

[`gnn_crossfit_transport`](trance.py) estimates direct, spillover and total effects in a target network. It uses a two-head graph neural network with cross-fitting and a transport correction.

## Quick start

Use Python 3.10–3.12 in a fresh environment.

```bash
python -m pip install -r requirements.txt
python smoke_cpu.py
```

The [example](smoke_cpu.py) runs on a small synthetic graph and prints `PASS` when all three estimates are finite. It needs no external data.

[MIT License](LICENSE)
