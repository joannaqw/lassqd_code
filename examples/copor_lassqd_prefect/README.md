# Distributed LASSQD for [Co(por)O(H₂O)]⁺

This runs LASSQD on [Co(por)O(H₂O)]⁺ through the same Prefect + QCSC workflow as
[`hchain_lassqd_prefect`](../hchain_lassqd_prefect). The orchestration (flow,
workers, records, manifests, restart) is unchanged; read that README for how it
works. Only the problem definition differs, and this file describes it and how
to run it.

## The problem

| | |
| --- | --- |
| Geometry | [`geometry.xyz`](geometry.xyz): UTPSSh-D3BJ gas-phase triplet, 41 atoms |
| Charge | +1 |
| Basis | Co def2-TZVP, O def2-SVPD, C/N/H def2-SVP (497 AOs) |
| Mean field | density-fitted (`def2-universal-jkfit`) RHF for 1et, ROHF for 3et |
| Fragment A | (14e,10o): all Co AOs, the oxo O, and the in-plane AOs of the four pyrrole N |
| Fragment B | (12e,12o): 2p_z and 3p_z of the 24 porphyrin C/N atoms (the π system) |
| Qubits | 20 (A) and 24 (B) |

Two spin states, selected per run by `"state"` in the parameters file:

| `state` | `mol.spin` | Fragment A | Fragment B |
| --- | --- | --- | --- |
| `3et` | 2 | (8α,6β), triplet | (6α,6β), singlet |
| `1et` | 0 | (7α,7β), singlet | (6α,6β), singlet |

The initial guess is built in two steps (`Problem.mo_initial`):

1. **Active-space selection** (`problem.select_active_orbitals`, AVAS-like).
   The doubly occupied and virtual spaces are each rotated into the orbitals of
   greatest overlap with MINAO reference functions (`settings.ACTIVE_REFERENCE`):
   Co 3d, oxo O 2p and the pyrrole-N in-plane 2p for A, porphyrin 2p_z for B.
   Each SOMO goes to the fragment it overlaps most (the 3et ROHF puts one SOMO on
   the porphyrin π system), and the doubly-occupied/virtual split between the
   fragments maximizes the total overlap. These rotations leave the mean-field
   density unchanged. The overlaps are logged by the capture stage. On this
   geometry, every selected orbital has overlap ≥ 0.86.
2. **Localization** (`mrh ... lasscf_guess.localize_init_guess` with
   `frags_by_AOs=True` and `freeze_cas_spaces=True`). The 22 orbitals are split
   into the fragments by the AO lists in `settings.FRAG_AOS`. LAS then sets the
   fragment electron counts in its initial guess.

Localizing the canonical HOMO/LUMO window directly does not work here: it puts
porphyrin π, diffuse and water orbitals into fragment A. `problem.check_fragment_aos`
fails if the AO indices stop matching the basis or atom order.

To start from orbitals computed elsewhere instead, replace
`select_active_orbitals` in `Problem.mo_initial` with a loader that returns
`(mo_coeff, mo_occ)`, with the 22 active orbitals at columns 89–110.

Everything that defines the numbers is in [`settings.py`](settings.py)
(geometry, basis, active spaces, SQD settings) and [`problem.py`](problem.py)
(mean field, LAS object, LUCJ circuit). Their SHA-256 digests, and the
geometry's, go into each run's `problem.json`, so a worker built from different
code is caught.

Density fitting changes absolute energies slightly, so compare these
energies only with other density-fitted calculations.

## Setup

As in the H-chain example, from the repository root:

```sh
git clone https://github.com/MatthewRHermes/mrh.git .deps/mrh
git -C .deps/mrh checkout f007765830b62c83aef5839119732a63f5e463e0
cd examples/copor_lassqd_prefect
uv sync --python 3.12 --python-preference only-managed --group fulqrum
```

Start a Prefect server on local disk (not a GPFS home):

```sh
export PREFECT_HOME=/tmp/prefect-$USER
.venv/bin/prefect server start &
export PREFECT_API_URL=http://127.0.0.1:4200/api
```

## Running

`blocks.rcc.toml` is for UChicago RCC Midway3. To use another cluster, copy
it and change `partition`, `account`, `extra_directives` (QOS) and `memory`.

```sh
# 1. Smoke test, all stages as local processes, 1 macrocycle, small SQD:
.venv/bin/python create_blocks.py --config blocks.rcc.toml --hpc-target local
.venv/bin/python exec.py params.smoke.3et.json

# 2. Real Slurm jobs with the Aer simulator:
.venv/bin/python create_blocks.py --config blocks.rcc.toml --hpc-target slurm
.venv/bin/python exec.py params.slurm.3et.json
.venv/bin/python exec.py params.slurm.1et.json

# 3. IBM hardware (needs a saved IBM Quantum account and runtime_backend set
#    in the blocks file):
.venv/bin/python exec.py params.runtime.3et.json
```

Each state gets its own run directory (`~/runs/copor-<state>-<target>`), and
every record, energy and job log for that run goes there. `energies.csv` holds
the energy for each macrocycle. Running `exec.py` again with the same run
directory resumes at the first macrocycle that has no committed `cycle.json`.

For a classical LASSCF reference from the same initial orbitals:

```sh
.venv/bin/python serial.py --classical-reference --state 3et --run-dir ~/runs/copor-3et-smoke
```

## Changes from the H-chain example

- `settings.py` and `problem.py`: the molecule, the DF mean field, AO-based
  fragments, and the per-state `STATES` table in place of the H₂₀ chain.
- `flow_params.py`: a required `state` field. `exec.py` and `serial.py`
  accept `--state`, and `flow.verify_problem_task` checks the state.
- `create_blocks.py`: an `extra_directives` key (used here for the QOS).
- `blocks.rcc.toml` and `params.{smoke,slurm,runtime}.{3et,1et}.json`.
