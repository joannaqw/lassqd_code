# Installation

Use Python 3.10+ with pip or uv in a virtual environment; conda is not required.
The installation was verified on Linux with Python 3.14.
The native dependencies need Git, Make, C/C++ and Fortran compilers, OpenMP,
and BLAS/LAPACK development libraries. On Debian/Ubuntu, install these once with:

```bash
sudo apt-get install python3-venv git build-essential gfortran libblas-dev liblapack-dev
```

## With pip

From the root of this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate

# Build prerequisites: PySCF must be installed before the native extensions build.
python -m pip install --upgrade \
  pip 'setuptools>=77' wheel setuptools-scm 'cmake>=3.19,<4' 'pyscf==2.14.0'
python -m pip install --no-build-isolation -e '.[sim]'
```

Pip builds pyscf-forge automatically. `--no-build-isolation` lets its build use
the installed PySCF and build tools. `pyproject.toml` pins PySCF 2.14.0 and
pyscf-forge commit `86776f9`, which contains the LAS module
([pyscf-forge#240](https://github.com/pyscf/pyscf-forge/pull/240)). That module
is not in a PyPI release of pyscf-forge yet, so the dependency points at GitHub.
Once a release includes it, replace the Git URL with a version requirement.
LASSQD also requires SciPy <1.18, because the LAS module's `LinearOperator`
subclasses are incompatible with SciPy 1.18.

The `sim` extra installs ffsim and Qiskit Aer for local circuit simulation, as
used by the tutorial and the examples; LASSQD itself does not need them.

On macOS, see [PySCF's installation guide](https://pyscf.org/install.html) for
compiler and OpenMP setup. On Windows, use Linux through WSL.

For the IBM hardware example, also run `python -m pip install -e '.[ibm]'`.

## With uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the
native prerequisites listed above, then run from the root of this repository:

```bash
uv sync --python 3.14
```

`uv sync` creates `.venv`, installs LASSQD and its development dependencies
(including ffsim and Qiskit Aer), and builds the native extensions automatically. `pyproject.toml` supplies the extra
build requirements, including CMake and the pinned PySCF version, in isolated
build environments. No separate Python build-tool installation or environment
activation is needed.

Subsequent setup only needs `uv sync`.

Run scripts with `uv run python path/to/script.py`. For the IBM hardware example,
install with `uv sync --extra ibm` and run with
`uv run --extra ibm python path/to/script.py`.

## Running the notebook

The [H₂₀ tutorial](lassqd.ipynb) uses Fulqrum for the SQD batch solver.
Fulqrum and ipykernel are included in the `dev` dependency group, which uv installs
by default. With pip, install that group explicitly as shown below.

For the small tutorial calculation, use one thread for OpenMP, OpenBLAS, and MKL
to avoid the overhead of coordinating many CPU threads. Set these variables in
your shell before starting Jupyter so the kernel inherits them before importing
the numerical libraries:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

After installing LASSQD, run from the repository root. With the pip environment
activated:

```bash
python -m pip install --group dev jupyterlab
python -m jupyterlab docs/lassqd.ipynb
```

With uv:

```bash
uv run --with jupyterlab python -m jupyterlab docs/lassqd.ipynb
```

Select the Python kernel from that environment, then run the cells in order.
Restart Jupyter and its kernel if you change the thread settings after launch.
For larger calculations, adjust the thread counts to the CPU resources available.

## Tests

With pip:

```bash
python -m pip install --group dev
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest
```

With uv, pytest is included in the default development group:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m pytest
```

## Building the documentation

```bash
uv run --group docs sphinx-build docs docs/_build/html
```

With pip, `python -m pip install --group docs` installs the documentation tools.
PySCF-Forge's LAS modules are mocked, so the documentation builds without the native dependencies.
