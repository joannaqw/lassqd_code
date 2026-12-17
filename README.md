# LASSQD

[![Tests](https://github.com/joannaqw/lassqd_code/actions/workflows/tests.yml/badge.svg)](https://github.com/joannaqw/lassqd_code/actions/workflows/tests.yml)

Sample-based quantum diagonalization (SQD) as a fragment solver for the localized
active space self-consistent field (LASSCF) method.
LASSQD is described in [this paper](https://doi.org/10.1073/pnas.2603914123).

> [!NOTE]
> This repository is under active development and the code here should not be considered stable. This is not an officially supported IBM Quantum software.

LASSQD combines [qiskit-addon-sqd](https://github.com/Qiskit/qiskit-addon-sqd) with
[PySCF-Forge](https://github.com/pyscf/pyscf-forge)'s RDM-based LASSCF
(`pyscf.mcscf.las.lasscf_rdm`). Both are installed as dependencies.

**Documentation:** <https://joannaqw.github.io/lassqd_code/>. It covers
installation, the H₂₀ tutorial, the user guide and the API reference.

## Quick start

LASSQD needs Python 3.10+, Git, Make, C/C++ and Fortran compilers, OpenMP, and
BLAS/LAPACK development libraries. On Debian/Ubuntu, with
[uv](https://docs.astral.sh/uv/getting-started/installation/), run from the root
of this repository:

```bash
sudo apt-get install git build-essential gfortran libblas-dev liblapack-dev
uv sync --python 3.14
```

See the
[installation guide](https://joannaqw.github.io/lassqd_code/installation.html)
for pip, macOS, the IBM extra, and running the notebook.

## Repository contents

| Path | Contents |
| --- | --- |
| [lassqd/](lassqd/) | LASSQD package |
| [docs/](docs/) | Sphinx documentation, including the [H₂₀ tutorial](docs/lassqd.ipynb) |
| [examples/](examples/README.md) | FeFe calculations with classical sampling, IBM hardware, and SQD-PDFT |
| [tests/](tests/) | pytest tests |
| [pyproject.toml](pyproject.toml) | Package metadata, dependencies, and development tools |
| [uv.lock](uv.lock) | Locked dependency versions for uv |

## Development

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m pytest
uv run --group docs sphinx-build docs docs/_build/html
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report issues and submit
changes.

## Citation

If you use LASSQD in your work, please cite it:

```bibtex
@article{wang2026lassqd,
  author = {Qiaohong Wang and Kevin J. Sung and Ruhee D'Cunha and Matthew R. Hermes and Tanvi Gujarati and Yukio Kawashima and Yu-ya Ohnishi and Gavin O. Jones and Mario Motta and Laura Gagliardi},
  title = {Localized sample-based quantum diagonalization for strongly correlated chemistry},
  journal = {Proceedings of the National Academy of Sciences},
  volume = {123},
  number = {28},
  pages = {e2603914123},
  year = {2026},
  doi = {10.1073/pnas.2603914123},
}
```

## License

LASSQD is licensed under the [Apache License 2.0](LICENSE). It depends on
[PySCF-Forge](https://github.com/pyscf/pyscf-forge), which is licensed under the
[Apache License 2.0](https://github.com/pyscf/pyscf-forge/blob/HEAD/LICENSE).
