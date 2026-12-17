# (C) Copyright IBM and The University of Chicago 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Constants and random-number streams shared by every stage of this example.

The problem is [Co(por)O(H2O)]+ in two LAS spin states, 3et and 1et.

This module is imported in the flow process as well as in every worker, so it
imports NumPy and the standard library only: never PySCF, Qiskit or
qiskit-addon-sqd. See the README for why that boundary matters.

Every random stream is a pure function of ``(SEED, cycle, ifrag)``, so a worker
process can re-derive the stream it needs without receiving any state from the
process that ran the previous stage.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

# Seed of every random stream, as in docs/lassqd.ipynb.
SEED = 12345

# --- [Co(por)O(H2O)]+: Co-O + N sigma donors (fragment A) and the porphyrin pi
# system (fragment B). Two spin states, chosen per run by params.json "state". ---

# The UTPSSh-D3BJ gas-phase triplet geometry (Angstrom); see geometry.xyz.
GEOMETRY = (Path(__file__).parent / "geometry.xyz").read_text().splitlines()[2:]
CHARGE = 1
BASIS = {
    "Co": "def2-tzvp",
    "N": "def2-svp",
    "O": "def2-svpd",
    "C": "def2-svp",
    "H": "def2-svp",
}
# Density fitting in the mean field and therefore in the LAS object; see
# lassqd.las._check_density_fitting. Compare only with other DF calculations.
AUXBASIS = "def2-universal-jkfit"
# PySCF compares its allocations with max_memory, in MB. The SQD
# subspaces live in the same process. Keep below blocks.*.toml's memory.
MAX_MEMORY = 50_000

NFRAGS = 2
# A: Co-O + sigma donors (14e,10o). B: the full porphyrin pi system (26e,24o),
# all 24 C/N p_z orbitals with the 26 pi electrons of the porphyrin dianion.
NCAS_SUB = (10, 24)

# Fragment definitions, as zero-based AO indices for the basis above (497 AOs;
# problem.check_fragment_aos checks them). Atoms in geometry.xyz order: 0 Co,
# 1 oxo O, 3-26 porphyrin C/N (N at 7, 10, 16, 20), 2 and 27-37 porphyrin H,
# 38-40 the axial water. Water and H belong to neither fragment.
#   A, Co-O + sigma donors (14e,10o): all 45 Co AOs (0-44), all 23 AOs of the
#      oxo O (45-67), and the in-plane (non-p_z) AOs of the four pyrrole N.
#      Ends up as 5 Co 3d, 3 oxo O 2p and 2 N sigma-donor orbitals.
#   B, porphyrin pi (26e,24o): 2p_z and 3p_z of the 24 porphyrin C/N atoms.
#      Ends up as all 24 porphyrin pi/pi* orbitals.
# The porphyrin lies roughly in the xy plane, so p_z is the pi system.
FRAG_AOS = (
    list(range(68))
    + [129, 130, 131, 132, 133, 135, 136, 138, 139, 140, 141, 142]
    + [171, 172, 173, 174, 175, 177, 178, 180, 181, 182, 183, 184]
    + [255, 256, 257, 258, 259, 261, 262, 264, 265, 266, 267, 268]
    + [311, 312, 313, 314, 315, 317, 318, 320, 321, 322, 323, 324],
    [
        78, 81, 92, 95, 106, 109, 120, 123, 134, 137, 148, 151,
        162, 165, 176, 179, 190, 193, 204, 207, 218, 221, 232, 235,
        246, 249, 260, 263, 274, 277, 288, 291, 302, 305, 316, 319,
        330, 333, 344, 347, 358, 361, 372, 375, 386, 389, 400, 403,
    ],
)  # fmt: skip

# Automatic active-space selection (AVAS-like, see problem.select_active_orbitals)
# against these MINAO valence functions, given as (atom indices, shell,
# components or None for all). A: Co 3d, the oxo O 2p and the in-plane 2p of the
# four pyrrole N (the sigma donors; Co 3d + O 2p alone give only 8 orbitals).
# B: 2p_z of the 24 porphyrin C/N atoms.
ACTIVE_REFERENCE = (
    (
        ((0,), "3d", None),
        ((1,), "2p", None),
        ((7, 10, 16, 20), "2p", ("x", "y")),
    ),
    ((tuple(range(3, 27)), "2p", ("z",)),),
)

# The closed-shell DF RHF both states share, shipped as an input rather than
# solved in every run: this RHF has several nearly degenerate solutions and
# does not reliably converge from PySCF's default guess. Cycle 0's capture
# copies it into the run directory. Set to None to solve the RHF instead.
# The LAS energies do not depend on it when INITIAL_ORBITALS is set: it only
# supplies e_rhf in problem.json, not the orbitals.
MEAN_FIELD = "rhf.chk"

# Initial orbitals per state: converged LASSCF orbitals from the collaborators,
# as molden files next to this module (same geometry, basis and AO order; see
# problem.load_initial_orbitals for the checks). Set a state to None to build
# its guess from the RHF instead (problem.select_active_orbitals followed by
# localization).
INITIAL_ORBITALS = {
    "3et": "PCoO_TPSSh_modest_gasopt_triplet_3et_LASSCF_10o12o.molden",
    "1et": "PCoO_TPSSh_modest_gasopt_triplet_1et_LASSCF_10o12o.molden",
}
# The active spaces of the LASSCF in those files, which is smaller than this
# example's: A (14e,10o) and B (12e,12o), at columns 89-98 and 99-110 after 89
# doubly occupied orbitals. load_initial_orbitals checks the files against this
# layout, then enlarges each fragment to NCAS_SUB by moving the core and
# virtual orbitals with the most overlap with its ACTIVE_REFERENCE into it
# (for B: 7 pi from the core, 5 pi* from the virtuals).
MOLDEN_NCAS_SUB = (10, 12)
MOLDEN_NELEC_SUB = (14, 12)

# The two LAS states, named as the collaborators name them. The leading number
# is the molecule's total spin multiplicity 2S+1. A LAS wavefunction is a
# product of fragment wavefunctions, so each state also fixes every fragment's
# spin (spin_sub = 2S+1 per fragment) and its (alpha, beta) electrons, at the
# maximal spin projection M_S = S. "spin" is the total 2S, recorded in
# problem.json; both states share one closed-shell RHF (mol.spin = 0) as the
# starting point, and LAS imposes the spins below.
STATES = {
    # Triplet (S = 1): A triplet, 8 alpha + 6 beta; B closed-shell singlet.
    # Both unpaired electrons on Co-O. (A triplet with one unpaired electron on
    # each fragment, i.e. a porphyrin radical, would be spin_sub = (2, 2).)
    "3et": {"spin": 2, "nelecas_sub": ((8, 6), (13, 13)), "spin_sub": (3, 1)},
    # Singlet (S = 0): A singlet, 7 alpha + 7 beta; B singlet, 13 alpha + 13 beta.
    "1et": {"spin": 0, "nelecas_sub": ((7, 7), (13, 13)), "spin_sub": (1, 1)},
}

# --- Circuits and sampling. ---

# One circuit per fragment (20 and 48 qubits), so each fragment's counts come
# from its own pub.
GROUPS = ((0,), (1,))
SHOTS = 10_000
# LUCJ ansatz: one layer, nearest-neighbour same-spin interactions and
# opposite-spin pairs (p, p) for p = 0, 4, 8, ...
N_REPS = 1
ALPHA_BETA_STRIDE = 4

# --- SQD defaults, overridable per run through params.json. ---

SQD_DEFAULTS = {
    "max_iterations": 2,
    "num_batches": 5,
    "samples_per_batch": 100,
    "max_dim": 150,
    "trim_ratio": 0.7,
    "carryover_ratio": 1.0,
    "symmetrize_spin": True,
    # eigsh tolerance of the batch solver
    "tol": 1e-12,
}

# --- The macrocycle loop. ---

MAX_CYCLES = 10
CONV_TOL = 1e-6

# Modules and data whose contents define the numerical problem. problem.json records
# their digests so a worker built from a different revision is detected rather
# than silently mixed into a run.
PROBLEM_MODULES = (
    "settings.py",
    "problem.py",
    "sqd_settings.py",
    "geometry.xyz",
    *([MEAN_FIELD] if MEAN_FIELD else []),
    *sorted(f for f in INITIAL_ORBITALS.values() if f),
)


def _root() -> list[np.random.Generator]:
    """The seed's independent child streams: sampler first, then one per fragment."""
    return np.random.default_rng(SEED).spawn(NFRAGS + 1)


def sampler_rng(cycle: int) -> np.random.Generator:
    """Macrocycle ``cycle``'s sampler stream, re-derived in every process.

    ``run_lassqd`` instead holds one sampler object whose stream advances across
    macrocycles and across the pubs of one job, and no record persists it; see
    the README's note on the serial reference.
    """
    return _root()[0].spawn(cycle + 1)[-1]


def solver_root(ifrag: int) -> np.random.Generator:
    """Fragment ``ifrag``'s solver stream, as ``docs/lassqd.ipynb`` derives it.

    ``FragmentSQD(seed=solver_root(i))`` spawns one child from it, so the serial
    reference and the distributed run give fragment ``i`` the same stream
    whatever order the fragments are solved in.
    """
    return _root()[1 + ifrag]


def sqd_options(overrides: dict | None = None) -> dict:
    """:data:`SQD_DEFAULTS` with ``overrides`` applied; unknown keys are rejected."""
    options = dict(SQD_DEFAULTS)
    if overrides:
        unknown = sorted(set(overrides) - set(options))
        if unknown:
            raise ValueError(f"unknown SQD settings: {', '.join(unknown)}")
        options.update(overrides)
    return options


def module_digests() -> dict[str, str]:
    """SHA-256 of each of :data:`PROBLEM_MODULES`, as stored in ``problem.json``."""
    here = Path(__file__).parent
    return {
        name: hashlib.sha256((here / name).read_bytes()).hexdigest()
        for name in PROBLEM_MODULES
    }
