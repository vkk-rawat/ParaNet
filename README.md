# ParaNet

A small proof-of-concept of distributed training for sequential deep learning models, written in plain NumPy and mpi4py. There is no autograd framework: every forward pass, backward pass and MPI message is written by hand, so the mechanics are easy to read.

The Python package is named `paranet`.

## What it implements

- Sequential models (deep MLPs) trained with SGD on MNIST.
- **Data parallel (DP)** training with interleaved communication and computation, similar to PyTorch's [DistributedDataParallel](https://arxiv.org/abs/2006.15704).
- **Pipeline parallel (PP)** training:
  - `naive` schedule, with one stage active at a time.
  - [GPipe](https://arxiv.org/abs/1811.06965) schedule, with interleaved forward passes followed by interleaved backward passes.
  - [PipeDream Flush](https://arxiv.org/abs/2006.09503) is not implemented yet; `--schedule pipedream` raises `NotImplementedError`.
- **Expert parallel (EP)** training of a top-k Mixture-of-Experts block, with experts sharded across processes.
- Any combination of DP, PP and EP.

## Setup

You need Python, an MPI runtime, and a few packages. Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy mpi4py pandas pyarrow scikit-learn
```

For the MPI runtime:

- **Linux / macOS**: install OpenMPI or MPICH with your package manager.
- **Windows**: `pip install impi-rt` installs Intel MPI into the virtual environment. `mpiexec` lands in `.venv\Library\bin`, which activation does not add to `PATH`, so add it yourself.

Then download MNIST (written to `data/mnist_784/`):

```bash
python data.py
```

## Usage

The number of processes given to `mpirun -n` must equal `dp * pp * ep`. With Intel MPI or MS-MPI, use `mpiexec` in place of `mpirun`.

```bash
# Sequential training
python train.py
# Data parallel
mpirun -n 4 python train.py --dp 4
# Pipeline parallel
mpirun -n 4 python train.py --pp 4 --schedule naive
# Data + pipeline parallel
mpirun -n 8 python train.py --dp 2 --pp 4 --schedule gpipe
# Mixture of Experts with data + expert parallelism
mpirun -n 4 python train.py --dp 2 --ep 2 --n-experts 4 --top-k 2 --epochs 3
# Mixture of Experts with data + pipeline + expert parallelism (--pp must be 1 or 2)
mpirun -n 8 python train.py --dp 2 --pp 2 --ep 2 --schedule gpipe
```

| Flag | Default | Meaning |
|---|---|---|
| `--dp` | 1 | Number of full model replicas |
| `--pp` | 1 | Number of pipeline stages |
| `--ep` | 1 | Number of expert shards; any value above 1 switches to the MoE model |
| `--schedule` | `naive` | Pipeline schedule: `naive` or `gpipe` |
| `--n-experts` | 4 | Experts in the MoE block; must be a multiple of `--ep` |
| `--top-k` | 2 | Experts each input is routed to |
| `--epochs`, `--lr` | 20, 0.006 | Apply to MoE runs only; the MLP runs use fixed values |
| `--visualize`, `--port` | off, 5000 | Live web dashboard for MLP runs; needs `flask`, `python-socketio`, `eventlet` |

## Example output

Measured on a 16-thread Windows 11 machine with Python 3.12 and Intel MPI 2021.20. Accuracy is on the 15% validation split.

**Sequential** (`python train.py`):

```
Epoch: 0, Time Spent: 0.22s, Accuracy: 8.24%
Epoch: 1, Time Spent: 6.15s, Accuracy: 14.70%
Epoch: 5, Time Spent: 29.31s, Accuracy: 21.22%
Epoch: 10, Time Spent: 57.70s, Accuracy: 27.51%
Epoch: 15, Time Spent: 86.02s, Accuracy: 56.03%
Epoch: 20, Time Spent: 115.57s, Accuracy: 88.92%
```

**Data + pipeline parallel** (`mpiexec -n 4 python train.py --dp 2 --pp 2 --schedule gpipe`):

```
Epoch: 0, Time Spent: 0.22s, Accuracy: 8.24%
Epoch: 1, Time Spent: 4.19s, Accuracy: 14.55%
Epoch: 5, Time Spent: 19.67s, Accuracy: 21.00%
Epoch: 10, Time Spent: 39.72s, Accuracy: 24.41%
Epoch: 15, Time Spent: 59.29s, Accuracy: 49.16%
Epoch: 20, Time Spent: 77.75s, Accuracy: 87.66%
```

**Mixture of Experts** (`mpiexec -n 4 python train.py --dp 2 --ep 2 --n-experts 4 --top-k 2 --epochs 3`):

```
[moe] world=4 DP=2 PP=1 EP=2
[moe] n_experts=4 top_k=2 local_bs=32 epochs=3
[moe] epoch=0 val_acc=7.56% elapsed=1.7s
[moe] epoch=1 val_acc=13.44% elapsed=19.8s
[moe] epoch=2 val_acc=28.16% elapsed=37.0s
[moe] DONE epochs=3 final_val_acc=38.79% total=53.4s
```

| Run | Processes | Epochs | Time | Final accuracy |
|---|---|---|---|---|
| Sequential | 1 | 20 | 115.6s | 88.92% |
| DP=2, PP=2, GPipe | 4 | 20 | 77.8s | 87.66% |
| MoE, DP=2, EP=2 | 4 | 3 | 53.4s | 38.79% |

The distributed MLP run tracks the sequential one closely but is not bit-identical to it. Each run ends with a check that all data-parallel replicas hold identical weights.

## Tests

The test is an MPI script, not a pytest suite. It checks that the expert-parallel MoE block produces the same outputs and gradients as a single-process MoE, both with and without token dropping.

```bash
PYTHONPATH=. mpirun -n 2 python tests/test_moe_ep.py
PYTHONPATH=. mpirun -n 4 python tests/test_moe_ep.py
```

```
[no_drop] PASSED (R=2)
[drop] PASSED (R=2)
ALL SCENARIOS PASSED
```

## Project layout

| Folder | What it does |
|---|---|
| `paranet/` | The library itself: layers, pipeline schedules, data loading and MPI helpers |
| `tests/` | MPI test that checks the expert-parallel MoE against a single-process MoE |
| `script/` | A standalone PyTorch + MPI data-parallel example, independent of `paranet` |
| `data/` | The prepared MNIST dataset, created by `data.py` and read by training (gitignored) |

Inside `paranet/`:

- `layers.py`: the layers (`Linear`, `ReLU`, `Softmax`, `MSELoss`, `Sequential`, `MLP`, `MoE`) with hand-written forward and backward passes.
- `functional.py`: the maths those layers call, and its gradients.
- `optimizer.py`: plain SGD.
- `pipe.py`: pipeline instructions, the `naive` and `gpipe` schedules, and the worker that executes them and syncs gradients.
- `dataset.py`: loads MNIST and gives each process its slice, cut into microbatches.
- `utils.py`: MPI helpers that build the DP/PP/EP process groups and exchange variable-size data.
- `server.py`: the optional monitoring dashboard.

At the top level, `train.py` is the entry point and `data.py` downloads and prepares MNIST.
