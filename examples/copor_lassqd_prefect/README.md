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
| Mean field | density-fitted (`def2-universal-jkfit`) closed-shell RHF, shared by both states, shipped as [`rhf.chk`](rhf.chk) |
| Fragment A | (14e,10o): Co–O unit and the pyrrole-N σ donors |
| Fragment B | (26e,24o): the full porphyrin π system |
| Qubits | 20 (A) and 48 (B); fragment B can only be sampled on hardware |

### Fragments

Atom indices are zero-based, in the order of `geometry.xyz` (0 Co, 1 oxo O,
2–37 porphyrin, 38–40 the axial water).

| | Fragment A: Co–O + σ donors | Fragment B: porphyrin π |
| --- | --- | --- |
| Active space | 14 electrons in 10 orbitals | 26 electrons in 24 orbitals |
| AOs it is localized on (`settings.FRAG_AOS`) | all 45 Co AOs, all 23 AOs of the oxo O (atom 1), and the in-plane (non-p_z) AOs of the four pyrrole N (atoms 7, 10, 16, 20); 116 AOs | 2p_z and 3p_z of the 24 porphyrin C/N atoms (atoms 3–26); 48 AOs |
| Orbitals it ends up with | 5 Co 3d, 3 oxo O 2p, and 2 N σ-donor combinations | all 24 porphyrin π/π* (26 π electrons of the porphyrin dianion) |
| Selection reference (`settings.ACTIVE_REFERENCE`) | MINAO Co 3d, oxo O 2p, N 2p_x/2p_y | MINAO C/N 2p_z |

The water ligand and the porphyrin H atoms are in neither fragment; their
orbitals stay inactive or virtual. The porphyrin lies roughly in the xy plane,
which is why "p_z" means the π system and "in-plane" means σ.

### Spin states: `3et` and `1et`

The labels are the ones the collaborators use. The leading number is the total
spin multiplicity 2S+1 of the molecule. Because a LAS wavefunction is a product
of fragment wavefunctions, each label also fixes **each fragment's** spin
(`spin_sub`), not just the total. Select one per run with `"state"` in the
parameters file.

| `state` | Whole molecule (2S+1) | Fragment A (14e,10o) | Fragment B (26e,24o) | `spin_sub` |
| --- | --- | --- | --- | --- |
| `3et` | triplet, S = 1 | triplet: 8α 6β, S = 1 | singlet: 13α 13β, S = 0 | (3, 1) |
| `1et` | singlet, S = 0 | singlet: 7α 7β, S = 0 | singlet: 13α 13β, S = 0 | (1, 1) |

So `3et` is specifically the triplet with both unpaired electrons on Co–O and a
closed-shell porphyrin. A triplet with one unpaired electron on each fragment
(a porphyrin radical) would need `spin_sub = (2, 2)` and different electron
counts; it is not one of these states. Both states use the maximal spin
projection (M_S = S).

Both states start from **the same closed-shell RHF orbitals**, and LAS imposes
the spins above. A 3et ROHF is not used. On this geometry it puts one
unpaired electron on the porphyrin π system, which is a different state from
`3et`, and sharing the starting orbitals is what you want when comparing the
two states.

The default initial orbitals now come from molden files (see "Initial
orbitals from molden files" below). Without them, the initial guess is built
from the RHF in two steps (`Problem.mo_initial`):

1. **Active-space selection** (`problem.select_active_orbitals`, AVAS-like).
   The RHF doubly occupied and virtual spaces are each rotated into the orbitals
   of greatest overlap with MINAO reference functions
   (`settings.ACTIVE_REFERENCE`): Co 3d, oxo O 2p and the pyrrole-N in-plane 2p
   for A, porphyrin 2p_z for B. Each fragment takes exactly as many doubly
   occupied orbitals as its LAS electron count allows (A: 7 doubly occupied + 3
   virtual; B: 13 + 11), so the starting charge distribution is the LAS one. These
   rotations leave the RHF density unchanged. The capture stage logs the
   overlaps.
2. **Localization** (`mrh ... lasscf_guess.localize_init_guess` with
   `frags_by_AOs=True` and `freeze_cas_spaces=True`). The 22 orbitals are split
   into the fragments by the AO lists in `settings.FRAG_AOS`. LAS then sets the
   fragment electron counts in its initial guess.

Localizing the canonical HOMO/LUMO window directly does not work here: it puts
porphyrin π, diffuse and water orbitals into fragment A. `problem.check_fragment_aos`
fails if the AO indices stop matching the basis or atom order.

Selecting by overlap alone would give fragment A an eighth doubly occupied
orbital (a third N σ combination, overlap 0.93), i.e. 16 electrons where LAS
wants 14. LAS then starts from a Co–O → porphyrin charge transfer; a test run
of that version started 0.28 Ha above the RHF. Enforcing the counts costs one
weak orbital instead: A's third virtual has overlap only ~0.19 with the
reference, and the LASSCF orbital steps have to improve it.

### Initial orbitals from molden files (the default)

By default both states instead start from converged LASSCF orbitals provided
by the collaborators, one molden file per state (`settings.INITIAL_ORBITALS`):

| `state` | File |
| --- | --- |
| `3et` | `PCoO_TPSSh_modest_gasopt_triplet_3et_LASSCF_10o12o.molden` |
| `1et` | `PCoO_TPSSh_modest_gasopt_triplet_1et_LASSCF_10o12o.molden` |

Each file has the same geometry, basis and AO order as `settings.py`. It comes
from a smaller LASSCF, A (14e,10o) + B (12e,12o) (`settings.MOLDEN_NCAS_SUB`):
columns 0–88 doubly occupied, 89–98 fragment A, 99–110 fragment B, and the rest
virtual. `problem.load_initial_orbitals` checks all of this when it loads a
file: the atoms and coordinates, the AO overlap matrix, the core/virtual
occupations, and each fragment's electron count (14 and 12). It then
Loewdin-orthonormalizes the orbitals, because molden's printed precision leaves
errors of about 1e-8.

Fragment B is then **enlarged to the full π system (26e,24o)**. The 7 core
orbitals and 5 virtual orbitals with the most porphyrin 2p_z character are
moved into B, next to its 12 LASSCF orbitals. The choice is clear-cut: the
chosen orbitals' overlaps with the 2p_z reference are 0.90–0.99 (core) and
0.88–0.93 (virtual), and the next ones are 0.14 and 0.05. The loader refuses any
selection without such a gap. These are rotations within the core and within
the virtuals, so the core density is unchanged. Finally every active orbital
must sit mostly on its own fragment's `FRAG_AOS`. The capture log prints the
overlaps. Fragment A's 10 orbitals are used as they are. The RHF still supplies the mean field, and
`e_rhf` in `problem.json` is still its energy; see below.

### The mean field (`rhf.chk`)

The closed-shell RHF is shipped as `rhf.chk` (`settings.MEAN_FIELD`) instead
of being solved in each run. This RHF has several nearly degenerate solutions,
and from PySCF's default guess it does not reliably converge within 200
cycles. Cycle 0's capture copies the file into the run directory as `mf.chk`.

**The LAS energies do not depend on which RHF solution this is.** The starting
orbitals come from the molden files, and every later orbital comes from LASSCF.
The RHF supplies only `e_rhf` in `problem.json`. `rhf.chk` is also not the
lowest closed-shell solution: a molden-seeded RHF reaches at least 0.155 Ha
lower without converging. So don't use `e_rhf` as a reference energy.

The molden files are listed in `PROBLEM_MODULES`, so their digests go into
`problem.json`. A run directory started from the RHF guess, or from
different molden files, therefore cannot be resumed with these. Use a new run
directory.

To go back to the RHF-based guess for a state, set its entry in
`settings.INITIAL_ORBITALS` to `None`.

Everything that defines the numbers is in [`settings.py`](settings.py)
(geometry, basis, active spaces, SQD settings) and [`problem.py`](problem.py)
(mean field, LAS object, LUCJ circuit). Their SHA-256 digests, and the
geometry's, go into each run's `problem.json`, so a worker built from different
code is caught.

Density fitting changes absolute energies slightly, so compare these
energies only with other density-fitted calculations.

## Setup

The steps are the H-chain example's. If you have run that example, you have
everything this one needs except its own environment: `pyproject.toml` and
`uv.lock` are identical to the H-chain's, but the blocks point at
**this** directory's `.venv`, so sync it here too. From the repository root,
with the [root README](../../README.md)'s `.deps/mrh` checkout in place:

```sh
cd examples/copor_lassqd_prefect
uv sync --python 3.12 --python-preference only-managed --group fulqrum
```

The H-chain README's notes on that command (compilers, BLAS, Fulqrum) apply
unchanged.

Start a Prefect server with its database on local disk (not a GPFS home),
exactly as for the H-chain:

```sh
export PREFECT_HOME=/var/tmp/prefect-$USER
.venv/bin/prefect server start &
export PREFECT_API_URL=http://127.0.0.1:4200/api
```

## Running

[`blocks.scc.toml`](blocks.scc.toml) is for the same cluster, partition and
account as the H-chain's `blocks.scc.toml`. It differs in two ways:

- **`block_prefix = "copor"`.** Every `params.*.json` here names that prefix,
  so the copor blocks are separate from the H-chain's `lassqd` blocks, which
  point at the H-chain directory. Don't run copor with the `lassqd` prefix.
- **Longer walltimes and more threads per stage,** sized for this problem.

To use another cluster, edit `partition`, `account` and `memory` as for the
H-chain.

```sh
.venv/bin/python create_blocks.py --config blocks.scc.toml --dry-run   # inspect first
.venv/bin/python create_blocks.py --config blocks.scc.toml

# One run per spin state; each has its own run directory. Sampling is on
# IBM hardware (see below).
.venv/bin/python exec.py params.runtime.3et.json
.venv/bin/python exec.py params.runtime.1et.json
```

Fragment B has 48 qubits, so **sampling has to run on IBM hardware**
(`params.runtime.{3et,1et}.json`). Aer's statevector simulator cannot hold 48
qubits, so this example has no Aer parameter files and no local smoke test,
unlike the H-chain's `params.smoke.json`, `params.slurm.json` and
`params.local.json`.

For the runtime path:

- **An IBM Quantum account must be saved** (`QiskitRuntimeService.save_account`)
  where both the flow process and the prepare jobs can read it, since the
  prepare stage compiles for the backend.
- **The backend is `ibm_torino`.** To use another one, change `runtime_backend`
  in `blocks.scc.toml` and `transpile_target` in both params files.
- **Start with one macrocycle,** `exec.py params.runtime.3et.json
  --max-cycles 1`, then rerun without the flag to continue in the same run
  directory.
- **Each macrocycle uses 10,000 shots per fragment.** The SQD settings are the
  defaults in `settings.SQD_DEFAULTS` (`samples_per_batch` 100, `max_dim` 150).
  Raise them through `"sqd"` in the params file if fragment B needs larger
  subspaces.

Each state gets its own run directory (`~/runs/copor-<state>-<target>`), and
every record, energy and job log for that run goes there. `energies.csv` holds
the energy for each macrocycle. Running `exec.py` again with the same run
directory resumes at the first macrocycle that has no committed `cycle.json`.
A run directory is tied to the code and input files that started it (see
`problem.json`), so after changing them use a new one.

`serial.py --classical-reference` is not usable at this size. It solves each
fragment exactly, and fragment B's (26e,24o) space has about 6×10¹²
determinants.

## Input files

Everything chemical that a run reads is in this directory:

| File | Contents |
| --- | --- |
| [`geometry.xyz`](geometry.xyz) | Geometry, Angstrom, 41 atoms |
| `PCoO_TPSSh_modest_gasopt_triplet_3et_LASSCF_10o12o.molden` | Initial orbitals for `3et` |
| `PCoO_TPSSh_modest_gasopt_triplet_1et_LASSCF_10o12o.molden` | Initial orbitals for `1et` |
| [`rhf.chk`](rhf.chk) | The closed-shell DF RHF (PySCF chkfile), E = −2512.954571627851 Ha |
| [`settings.py`](settings.py) | Charge, basis, fragments, states, SQD settings |

## Site notes: UChicago RCC (Midway3)

[`blocks.rcc.toml`](blocks.rcc.toml) is the configuration this example was
tested with on Midway3. Two site-specific points. The workflow itself needs no
changes for RCC.

- **Prefect's database must not be in `/tmp`.** RCC's Slurm epilog deletes *all*
  of a user's `/tmp` files on a node whenever any of their jobs ends there. A
  flow running inside a Slurm job loses its database as soon as the first stage
  job on the same node finishes, and fails with
  `sqlite3.OperationalError: unable to open database file`. Use the per-job
  local scratch, which is removed only when that job ends:
  `export PREFECT_HOME=$TMPDIR/prefect`.
- **Building the environment.** Unset the shared PySCF paths first, or
  pyscf-forge's build writes into the shared installation and fails. Use the
  system gcc and OpenBLAS:

  ```sh
  unset PYTHONPATH PYSCF_EXT_PATH
  module load gcc/13.2.0 openblas/0.3.29
  export BLA_VENDOR=OpenBLAS CMAKE_PREFIX_PATH=/software/openblas-0.3.29-el8-x86_64
  export LDFLAGS="-Wl,-rpath,/software/openblas-0.3.29-el8-x86_64/lib -Wl,-rpath,/software/gcc-13.2.0-el8-x86_64/lib64"
  uv sync --python 3.12 --python-preference only-managed --group fulqrum
  ```

  Fulqrum's compiled code then needs gcc 13's libstdc++ at run time, which is
  why `blocks.rcc.toml` sets `LD_LIBRARY_PATH`.

## Changes from the H-chain example

- `settings.py` and `problem.py`: the molecule, the DF RHF, AO-based fragments,
  the initial orbitals (molden files, or the AVAS-like selection from the RHF),
  and the per-state `STATES` table in place of the H₂₀ chain.
- `sqd_settings.py` and `solve_worker.py`: `symmetrize_spin` is switched off for
  a fragment with unequal α and β electrons (3et fragment A), which
  qiskit-addon-sqd otherwise rejects.
- `flow_params.py`: a required `state` field. `exec.py` and `serial.py`
  accept `--state`, and `flow.verify_problem_task` checks the state.
- `create_blocks.py`: an optional `extra_directives` key (a QOS on RCC; the scc
  file doesn't need it).
- `blocks.scc.toml`: `block_prefix = "copor"` and longer walltimes;
  `blocks.rcc.toml` for Midway3.
- `params.runtime.{3et,1et}.json` in place of `params.*.json`; no Aer or local
  parameter files, because fragment B has 48 qubits.

Every other file (the flow, the workers, records, manifests, `compare_runs.py`,
`pyproject.toml`, `uv.lock`) is identical to the H-chain example's.
