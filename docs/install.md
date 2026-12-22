# Installation

sbikit needs Python 3.11 or newer.

## From GitHub

```bash
pip install git+https://github.com/D-Gebauer/sbikit
```

To work on the code and run the tests and the example notebook, install a
clone in editable mode:

```bash
git clone https://github.com/D-Gebauer/sbikit
cd sbikit
pip install -e ".[test,examples]"
```

One test compares the TARP coverage with the
[`tarp`](https://github.com/Ciela-Institute/tarp) package and is skipped
without it: `pip install git+https://github.com/Ciela-Institute/tarp` (the
release on PyPI, 0.1.1, fails that test).

## Dependencies

pip installs `numpy >= 2.0`, `sbi 0.27`, `zuko 1.6`, `optuna >= 4.0` and
[`torchemcee`](https://github.com/D-Gebauer/torchemcee) `>= 0.2.0` (from
GitHub). The `sbi` and `zuko` versions are pinned because saved flows depend on
their layer names. PyTorch comes in through `sbi`.

## Choosing the PyTorch build

For a particular PyTorch build (CPU-only, a specific CUDA version), install
`torch` first, from the index the
[PyTorch installation page](https://pytorch.org/get-started/locally/) gives for
it, and sbikit afterwards. For example, for the CPU-only build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/D-Gebauer/sbikit
```

Everything in sbikit runs on the CPU. Training and sampling take a `device`
argument, `"cpu"` (the default), `"cuda"`, `"mps"` or `"auto"`; see
[General behaviour](conventions.md).

## Checking the installation

```python
import sbikit as sk

print(sk.__version__)
print(sk.resolve_device("auto"))     # "cuda" if there is a GPU, else "mps" or "cpu"
```

To run the test suite from a clone:

```bash
python -m pytest                    # on the CPU
python -m pytest --device cuda      # on the GPU
python -m pytest -m "not slow"      # skip the longest tests
```
