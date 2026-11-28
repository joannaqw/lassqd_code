"""Constants and random-number streams shared by every stage of this example.

The problem is [Co(por)O(H2O)]+ in two LAS spin states, 3et and 1et.

This module is imported in the flow process as well as in every worker, so it
imports NumPy and the standard library only: never mrh, PySCF, Qiskit or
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
# PySCF and mrh compare their allocations with max_memory, in MB. The SQD
# subspaces live in the same process. Keep below blocks.*.toml's memory.
MAX_MEMORY = 50_000

NFRAGS = 2
NCAS_SUB = (10, 12)

# Fragment A: all Co AOs, all AOs of the oxo O (atom 1) and the in-plane AOs of
# the four pyrrole N. Fragment B: 2pz and 3pz of the 24 porphyrin C/N atoms.
# Zero-based AO indices for the basis above (497 AOs); problem.py checks them.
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

# Per state: mol.spin (2S), active electrons (alpha, beta) per fragment, and
# fragment multiplicities 2S+1.
STATES = {
    # A (14e,10o) triplet + B (12e,12o) singlet
    "3et": {"spin": 2, "nelecas_sub": ((8, 6), (6, 6)), "spin_sub": (3, 1)},
    # A (14e,10o) singlet + B (12e,12o) singlet
    "1et": {"spin": 0, "nelecas_sub": ((7, 7), (6, 6)), "spin_sub": (1, 1)},
}

# --- Circuits and sampling. ---

# One circuit per fragment (20 and 24 qubits), so each fragment's counts come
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
PROBLEM_MODULES = ("settings.py", "problem.py", "sqd_settings.py", "geometry.xyz")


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
