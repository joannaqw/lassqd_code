# Contributing to LASSQD

Thank you for your interest in contributing to LASSQD! This document describes
how to report problems and how to submit changes.

All contributors are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting issues

Please report bugs and request features in the
[issue tracker](https://github.com/joannaqw/lassqd_code/issues). Before opening a
new issue, check whether an existing issue already covers it. A good bug report
includes:

- The versions of LASSQD, Python, PySCF, PySCF-Forge, and qiskit-addon-sqd, and
  your operating system.
- A minimal script that reproduces the problem.
- The full error message or traceback, or a description of the expected and
  actual results.

## Setting up a development environment

LASSQD builds PySCF-Forge from source, so you need the native build
prerequisites described in the
[installation guide](https://joannaqw.github.io/lassqd_code/installation.html).
On Debian/Ubuntu, with [uv](https://docs.astral.sh/uv/getting-started/installation/),
run from the root of your clone:

```bash
sudo apt-get install git build-essential gfortran libblas-dev liblapack-dev
uv sync
```

This creates `.venv` and installs LASSQD in editable mode along with the `dev`
dependency group (pytest, ruff, and the simulation packages the tests and
tutorial use).

## Making changes

1. Fork the repository and create a branch for your change.
2. Make your change, adding or updating tests in [tests/](tests/) as needed.
3. Update the documentation in [docs/](docs/) if your change affects the public
   API or user-facing behavior. Public functions and classes should have
   docstrings, since the API reference is generated from them.
4. Run the checks below.
5. Open a pull request against `main` that explains what the change does and
   why. Link any related issues.

New source files should start with the copyright header used in the existing
files, for example [lassqd/\_\_init\_\_.py](lassqd/__init__.py).

### Running the tests

Run the test suite single-threaded, as CI does:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m pytest
```

### Linting and formatting

The code is linted and formatted with [ruff](https://docs.astral.sh/ruff/):

```bash
uv run ruff check .
uv run ruff format .
```

### Building the documentation

```bash
uv run --group docs sphinx-build -W --keep-going docs docs/_build/html
```

CI builds the documentation with warnings treated as errors, so fix any warnings
before opening a pull request. The built site is in `docs/_build/html`.
