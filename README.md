# see

`see` is a Python package for safe exploration experiments based on grid models and Bellman-style safe set expansion.

This repository contains the reference implementation for the IEEE TPAMI paper:

**On the Equilibrium Between Feasible Zone and Uncertain Model in Safe Exploration**  
Yujie Yang, Zhilong Zheng, and Shengbo Eben Li  
IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 48, no. 7, pp. 8344-8360, 2026  
Link: [IEEE Xplore](https://ieeexplore.ieee.org/document/11419867)

## Repository layout

- `see/`: installable Python package.
- `see/python_timer.py`: timer utility included in the package.
- `script/`: runnable experiment and plotting scripts.
- `data/`: generated experiment outputs, created automatically when scripts run.
- `figure/`: generated plots, created automatically when plotting scripts run.

## Requirements

- Python 3.9 or newer
- `pip`

Python dependencies used in this repository:

- Installed by `pip install .`: `gymnasium`, `matplotlib`, `numpy`
- Additional runtime dependencies used by the experiment scripts: `jax`

Install the extra dependencies manually if you want to run the provided scripts.

## Installation

Use `conda` and create an environment named `see`.

1. Create the environment:

```bash
conda create -n see python=3.9 -y
```

2. Activate the environment:

```bash
conda activate see
```

3. Upgrade packaging tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

4. Install this package:

```bash
pip install -e .
```

5. Install JAX.

For most users, the JAX documentation recommends the following CPU-only install command:

```bash
pip install -U jax
```

This CPU installation applies to Linux, macOS, and Windows. On macOS, JAX does not support GPU execution, so use the same CPU install command.

If you are using Linux with an NVIDIA GPU, the JAX documentation lists the following common CUDA 13 install command:

```bash
pip install -U "jax[cuda13]"
```

Before using a GPU install, check the official JAX installation page for the latest platform and driver compatibility:

https://docs.jax.dev/en/latest/installation.html

## Verify the installation

Run the following command in the repository root:

```bash
python -c "import see; import see.python_timer; print('see import ok')"
```

If this prints `see import ok`, the package itself is installed correctly.

Note that the experiment scripts also require `jax`. If `import see` works but a script fails with `ModuleNotFoundError: No module named 'jax'`, install JAX following the instructions above.

## How to use

### 1. Import the package in Python

```python
from see.bellman import compute_optimal_q
from see.model.uncertain import UncertainModel
from see.utils.make import make_model
from see.python_timer import Timeit
```

### 2. Run an experiment script

The repository provides three example experiment scripts:

- `script/test_pendulum_bellman.py`
- `script/test_double_integrator_bellman.py`
- `script/test_unicycle_bellman.py`

Example:

```bash
python script/test_pendulum_bellman.py
```

This script will:

1. Build the chosen model and grid.
2. Compute the safe region iteratively.
3. Save results into the `data/` directory as an `.npz` file.

### 3. Run an experiment with custom parameters

Example:

```bash
python script/test_pendulum_bellman.py \
  --model Pendulum \
  --ord 2.0 \
  --r0 3.0 \
  --L 3.0 \
  --Lx 3.0 \
  --Lu 2.0 \
  --rx 3.0 \
  --ru 2.0
```

Common parameters:

- `--model`: model name such as `Pendulum`, `DoubleIntegrator`, `Unicycle`
- `--ord`: norm order
- `--r0`: initial safe radius
- `--L`, `--Lx`, `--Lu`: Lipschitz-related constants used by the update rule
- `--rx`, `--ru`: state and action range parameters for the grid

### 4. Plot saved results

After generating experiment data, run:

```bash
python script/plot_from_data.py
```

The plotting script reads `.npz` files from `data/` and saves figures into `figure/`. By default, `script/plot_from_data.py` contains preset experiment names for the paper figures. If you run a different script or use custom parameters, edit the `exp_name` value in `script/plot_from_data.py` so that it matches the generated `.npz` filename.

## Output files

When scripts run successfully, the repository may create:

- `data/*.npz`: saved experiment data
- `figure/*`: generated plots

These output directories are not required before installation. They are created automatically when needed.

The provided Bellman experiment scripts for `Pendulum`, `DoubleIntegrator`, and `Unicycle` are the main supported entry points in this repository snapshot.

## Citation

If you find this repository useful, please cite:

```bibtex
@article{yang2026equilibrium,
  title={On the Equilibrium Between Feasible Zone and Uncertain Model in Safe Exploration},
  author={Yang, Yujie and Zheng, Zhilong and Li, Shengbo Eben},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={48},
  number={7},
  pages={8344--8360},
  year={2026},
  doi={10.1109/TPAMI.2026.3669907}
}
```
