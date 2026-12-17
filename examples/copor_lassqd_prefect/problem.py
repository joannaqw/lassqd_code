# (C) Copyright IBM and The University of Chicago 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""The molecular problem: [Co(por)O(H2O)]+, its LAS object, circuits and compilation.

Two fragments: A is (14e,10o) on Co-O and the pyrrole-N sigma donors, B is
(26e,24o), the full porphyrin pi system. The spin state, ``"3et"`` or ``"1et"``,
comes from the run's ``params.json``; see ``settings.STATES``.

This module imports PySCF, ffsim and Qiskit. It must **never** import
``qiskit_addon_sqd``: the capture and replay workers import it, and SQD
initializes MPI at import time whenever a launcher variable such as
``SLURM_NTASKS`` is set and mpi4py is installed. ``tests/test_imports.py`` makes
that a rule of the library; this example keeps it by putting everything SQD
needs in ``sqd_settings.py``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import ffsim
import numpy as np
from lassqd import LASSCF, Fragment
from pyscf import cc, gto, lib, scf
from pyscf.lib import logger
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

import settings

# Basis gates of the "unmapped" compilation target: a universal set on virtual
# qubits, with no coupling map, so no layout or routing is applied.
UNMAPPED_BASIS_GATES = ("id", "rz", "sx", "x", "cx")


def state_settings(state: str) -> dict:
    """``settings.STATES[state]``, with a readable error for an unknown name."""
    try:
        return settings.STATES[state]
    except KeyError:
        raise ValueError(
            f"unknown state {state!r}; expected one of {sorted(settings.STATES)}"
        ) from None


def build_molecule() -> gto.Mole:
    """[Co(por)O(H2O)]+, closed shell (``mol.spin = 0``) for the RHF reference.

    Both states use this molecule and its RHF. The spin of the LAS state comes
    from ``nelecas_sub`` and ``spin_sub`` (``settings.STATES``), not from
    ``mol.spin``; PySCF-Forge builds a 3et LAS on it without complaint.
    """
    return gto.M(
        atom="\n".join(settings.GEOMETRY),
        unit="Angstrom",
        basis=settings.BASIS,
        charge=settings.CHARGE,
        spin=0,
        max_memory=settings.MAX_MEMORY,
        verbose=0,
    )


def check_fragment_aos(mol: gto.Mole) -> None:
    """Fail loudly if ``settings.FRAG_AOS`` no longer matches the basis.

    The AO indices are only meaningful for this geometry's atom order and basis:
    fragment A must start with every Co AO, and fragment B must be p_z only.
    """
    labels = mol.ao_labels()
    frag_a, frag_b = settings.FRAG_AOS
    if mol.nao != 497 or set(frag_a) & set(frag_b):
        raise ValueError(f"FRAG_AOS do not match this basis ({mol.nao} AOs)")
    co_aos = [i for i, label in enumerate(labels) if label.split()[1] == "Co"]
    if not set(co_aos) <= set(frag_a):
        raise ValueError("fragment A does not contain every Co AO")
    if not all(labels[i].split()[2].endswith("pz") for i in frag_b):
        raise ValueError("fragment B contains AOs other than p_z")


def build_mean_field(
    mol: gto.Mole, chkfile: str | os.PathLike | None = None
) -> scf.hf.RHF:
    """Density-fitted closed-shell RHF for ``mol``, cached in ``chkfile``.

    Read from ``chkfile`` if it exists, else from the shipped
    ``settings.MEAN_FIELD`` (and copied to ``chkfile``), else solved. Solving
    is a fallback: from PySCF's default guess this RHF does not reliably
    converge.

    One RHF serves both states, so 3et and 1et start from the same orbitals.
    (A 3et ROHF is a different state here: it puts one unpaired electron on the
    porphyrin pi system, while 3et has both on Co-O.)

    Without the cache every job of every macrocycle reruns RHF, and a capture
    job at 8 threads and a replay job at 16 can differ in the last bits of
    ``mf.mo_coeff`` -- around 1e-15, well inside ``lassqd.las.REPLAY_ATOL``, so
    not a failure, but the cache removes the question. Only cycle 0's capture
    writes the file, so no two jobs race for it.

    Args:
        mol: The molecule.
        chkfile: Where to cache the converged orbitals. None always solves.

    Returns:
        The converged mean field.

    Raises:
        RuntimeError: If the mean field does not converge.
    """
    mf = scf.RHF(mol).density_fit(auxbasis=settings.AUXBASIS)
    mf.max_memory = settings.MAX_MEMORY
    mf.max_cycle = 200
    mf.level_shift = 0.2
    source = chkfile if chkfile is not None and Path(chkfile).exists() else None
    if source is None and settings.MEAN_FIELD:
        # The shipped mean field (see settings.MEAN_FIELD).
        source = Path(__file__).parent / settings.MEAN_FIELD
    if source is not None:
        stored = lib.chkfile.load(str(source), "scf")
        mf.mo_coeff = np.asarray(stored["mo_coeff"])
        mf.mo_energy = np.asarray(stored["mo_energy"])
        mf.mo_occ = np.asarray(stored["mo_occ"])
        mf.e_tot = float(stored["e_tot"])
        mf.converged = True
        if chkfile is not None and not Path(chkfile).exists():
            _save_mean_field(mf, chkfile)
        return mf
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(
            "the mean field did not converge; inspect the mean-field calculation"
        )
    if chkfile is not None:
        _save_mean_field(mf, chkfile)
    return mf


def _save_mean_field(mf: scf.hf.RHF, chkfile: str | os.PathLike) -> None:
    """Write the converged orbitals, through a temporary file and one rename."""
    chkfile = Path(chkfile)
    temporary = chkfile.with_name(f"{chkfile.name}.{os.getpid()}.tmp")
    lib.chkfile.save(
        str(temporary),
        "scf",
        {
            "e_tot": float(mf.e_tot),
            "mo_coeff": np.asarray(mf.mo_coeff),
            "mo_energy": np.asarray(mf.mo_energy),
            "mo_occ": np.asarray(mf.mo_occ),
        },
    )
    os.replace(temporary, chkfile)


@dataclass
class Problem:
    """The molecule, its mean field and the LAS object every stage rebuilds.

    Attributes:
        mol: The molecule.
        mf: The converged closed-shell RHF reference.
        las: PySCF-Forge's RDM-based LASSCF object for this fragmentation.
        state: ``"3et"`` or ``"1et"``.
    """

    mol: gto.Mole
    mf: scf.hf.RHF
    las: object
    state: str

    @cached_property
    def mo_initial(self) -> np.ndarray:
        """Localized initial orbitals, which only macrocycle 0 needs.

        If ``settings.INITIAL_ORBITALS`` names a molden file for this state,
        its orbitals are used as they are (:func:`load_initial_orbitals`); they
        are already LASSCF orbitals localized on the fragments.

        Otherwise :func:`select_active_orbitals` first moves the orbitals with Co 3d /
        oxo O 2p (A) and porphyrin p_z (B) character into the active window;
        localizing the canonical HOMO/LUMO window directly gives porphyrin pi,
        diffuse and water orbitals in fragment A. The window is then split into
        fragments by ``settings.FRAG_AOS`` without touching the inactive and
        virtual orbitals (``freeze_cas_spaces=True``).
        """
        if settings.INITIAL_ORBITALS.get(self.state):
            mo = load_initial_orbitals(self.mol, self.state)
            overlap = mo.T @ self.mf.get_ovlp() @ mo
            np.testing.assert_allclose(overlap, np.eye(mo.shape[1]), atol=1e-10, rtol=0)
            return mo
        mo = select_active_orbitals(self.mf, self.state)
        # No mo_occ: with it, the localizer forces each fragment to its nominal number of
        # doubly occupied orbitals, which moved an N sigma orbital into B and a
        # pi* into A for 1et. The window's orbitals are split by FRAG_AOS only;
        # LAS imposes the fragment electron counts in its initial guess.
        mo = self.las.localize_init_guess(
            [list(f) for f in settings.FRAG_AOS],
            mo,
            freeze_cas_spaces=True,
            frags_by_AOs=True,
        )
        overlap = mo.T @ self.mf.get_ovlp() @ mo
        np.testing.assert_allclose(overlap, np.eye(mo.shape[1]), atol=1e-10, rtol=0)
        return mo

    def record(self) -> dict:
        """The contents of ``problem.json``; see :func:`write_problem_record`."""
        spec = state_settings(self.state)
        return {
            "nfrags": settings.NFRAGS,
            "seed": settings.SEED,
            "state": self.state,
            "charge": settings.CHARGE,
            "spin": spec["spin"],
            "mean_field": "closed-shell RHF, shared by both states",
            "basis": dict(settings.BASIS),
            "auxbasis": settings.AUXBASIS,
            "natoms": self.mol.natm,
            "nelectron": self.mol.nelectron,
            "nao": int(self.mf.mo_coeff.shape[1]),
            "ncas_sub": list(settings.NCAS_SUB),
            "nelecas_sub": [list(n) for n in spec["nelecas_sub"]],
            "spin_sub": list(spec["spin_sub"]),
            "e_rhf": float(self.mf.e_tot),
            "module_digests": settings.module_digests(),
        }


def reference_projector(mol: gto.Mole, reference) -> np.ndarray:
    """``S12 S22^-1 S21``: the AO-basis projector onto the named MINAO functions.

    Args:
        mol: The molecule.
        reference: ``(atoms, shell, components)`` triples; see
            ``settings.ACTIVE_REFERENCE``.
    """
    pmol = mol.copy()
    pmol.basis = "minao"
    pmol.build(False, False)
    picked = [
        i
        for i, (atom, _, shell, comp) in enumerate(pmol.ao_labels(fmt=False))
        for atoms, want_shell, comps in reference
        if atom in atoms and shell == want_shell and (comps is None or comp in comps)
    ]
    if not picked:
        raise ValueError(f"no MINAO functions match {reference}")
    s12 = gto.intor_cross("int1e_ovlp", mol, pmol)[:, picked]
    s22 = pmol.intor_symmetric("int1e_ovlp")[np.ix_(picked, picked)]
    return s12 @ np.linalg.solve(s22, s12.T)


def _overlap_spectrum(coeff: np.ndarray, projector: np.ndarray):
    """Eigenvalues (descending) and eigenvectors of ``C^T P C``."""
    if coeff.shape[1] == 0:
        return np.zeros(0), np.zeros((0, 0))
    values, vectors = np.linalg.eigh(coeff.T @ projector @ coeff)
    return values[::-1], vectors[:, ::-1]


def select_active_orbitals(
    mf: scf.hf.RHF, state: str, verbose: bool = True
) -> np.ndarray:
    """Build the active window from the RHF orbitals, AVAS-style, per fragment.

    Localizing the canonical HOMO/LUMO window directly gives porphyrin pi,
    diffuse and water orbitals in fragment A, and picking whole canonical MOs
    is no better because the Co 3d character is spread over many of them. So,
    as in AVAS, the doubly occupied and the virtual spaces are each rotated
    into the orbitals of greatest overlap with a fragment's
    ``settings.ACTIVE_REFERENCE``, which leaves the RHF determinant unchanged.

    Each fragment with ``N`` active electrons in ``n`` orbitals takes exactly
    ``N / 2`` doubly occupied and ``n - N / 2`` virtual orbitals (A: 7 + 3,
    B: 13 + 11), so the window's charge distribution is the LAS one. (Choosing
    the split by overlap alone gave A 8 doubly occupied orbitals, i.e. 16
    electrons, and LAS then started from a Co-O -> porphyrin charge transfer.)
    Fragments are filled in order, each from what the previous ones left. The
    counts are the same for 3et and 1et; LAS sets the fragment spins.

    Returns:
        The orbitals ``(inactive, active A, active B, virtual)``.

    Raises:
        ValueError: If ``mf`` is not closed shell, or a fragment's electron
            count is odd or exceeds twice its orbitals.
    """
    spec = state_settings(state)
    occ = np.asarray(mf.mo_occ)
    if np.any((occ != 0) & (occ != 2)):
        raise ValueError("select_active_orbitals needs a closed-shell RHF")
    mo = np.asarray(mf.mo_coeff)
    docc, virt = mo[:, occ == 2], mo[:, occ == 0]
    log = logger.new_logger(mf.mol, logger.INFO if verbose else logger.QUIET)
    blocks = []
    for ifrag, (ncas, (na, nb), reference) in enumerate(
        zip(settings.NCAS_SUB, spec["nelecas_sub"], settings.ACTIVE_REFERENCE)
    ):
        nelec = na + nb
        if nelec % 2 or nelec > 2 * ncas:
            raise ValueError(f"fragment {ifrag}: cannot hold {nelec} electrons")
        ndocc, nvirt = nelec // 2, ncas - nelec // 2
        projector = reference_projector(mf.mol, reference)
        values_d, vectors_d = _overlap_spectrum(docc, projector)
        values_v, vectors_v = _overlap_spectrum(virt, projector)
        log.info(
            "fragment %d: %d docc overlaps %s (next %s); %d virt overlaps %s (next %s)",
            ifrag,
            ndocc,
            np.round(values_d[:ndocc], 3).tolist(),
            np.round(values_d[ndocc : ndocc + 1], 3).tolist(),
            nvirt,
            np.round(values_v[:nvirt], 3).tolist(),
            np.round(values_v[nvirt : nvirt + 1], 3).tolist(),
        )
        blocks.append(
            np.hstack([docc @ vectors_d[:, :ndocc], virt @ vectors_v[:, :nvirt]])
        )
        docc = docc @ vectors_d[:, ndocc:]
        virt = virt @ vectors_v[:, nvirt:]
    return np.hstack([docc, *blocks, virt])


def load_initial_orbitals(mol: gto.Mole, state: str) -> np.ndarray:
    """The orbitals of ``settings.INITIAL_ORBITALS[state]``, checked against ``mol``.

    The molden file must describe this molecule in this basis and AO order, with
    the orbitals ordered (doubly occupied, active A, active B, virtual) for the
    active spaces ``settings.MOLDEN_NCAS_SUB``. Each fragment is then enlarged
    to ``settings.NCAS_SUB`` (:func:`_enlarge_fragments`). Each check fails
    loudly rather than letting a mismatched file start a run:

    * same elements and coordinates (to 1e-6 Bohr), and the same AO overlap
      matrix (to 1e-6), so the basis and AO order match;
    * occupations 2 in the core, 0 in the virtuals, and each fragment's window
      holding ``settings.MOLDEN_NELEC_SUB`` electrons;
    * each active orbital has most of its Mulliken weight on its own
      fragment's ``settings.FRAG_AOS``.

    Molden prints coefficients to limited precision (orthonormality ~1e-8), so
    the orbitals are Loewdin-orthonormalized in ``mol``'s metric.

    Raises:
        ValueError: If any check fails.
    """
    from pyscf.tools import molden

    path = Path(__file__).parent / settings.INITIAL_ORBITALS[state]
    mmol, _, mo, occ, _, _ = molden.load(str(path))
    mo, occ = np.asarray(mo), np.asarray(occ)
    if mmol.natm != mol.natm or any(
        mmol.atom_pure_symbol(i) != mol.atom_pure_symbol(i) for i in range(mol.natm)
    ):
        raise ValueError(f"{path.name}: atoms differ from geometry.xyz")
    if np.abs(mmol.atom_coords() - mol.atom_coords()).max() > 1e-6:
        raise ValueError(f"{path.name}: coordinates differ from geometry.xyz")
    ovlp = mol.intor_symmetric("int1e_ovlp")
    if mmol.nao != mol.nao or mo.shape != (mol.nao, mol.nao):
        raise ValueError(f"{path.name}: {mmol.nao} AOs, expected {mol.nao}")
    if np.abs(gto.intor_cross("int1e_ovlp", mmol, mol) - ovlp).max() > 1e-6:
        raise ValueError(f"{path.name}: basis or AO order differs from settings")

    # The file's own layout (settings.MOLDEN_NCAS_SUB / MOLDEN_NELEC_SUB).
    ncas_file, nelec_file = settings.MOLDEN_NCAS_SUB, settings.MOLDEN_NELEC_SUB
    ncore = (mol.nelectron - sum(nelec_file)) // 2
    bounds = np.cumsum([ncore, *ncas_file])
    if np.abs(occ[:ncore] - 2).max() > 1e-4 or np.abs(occ[bounds[-1] :]).max() > 1e-4:
        raise ValueError(
            f"{path.name}: expected {ncore} doubly occupied orbitals, then "
            f"{sum(ncas_file)} active, then empty virtuals"
        )
    for ifrag, nelec in enumerate(nelec_file):
        window = slice(bounds[ifrag], bounds[ifrag + 1])
        if abs(occ[window].sum() - nelec) > 1e-2:
            raise ValueError(
                f"{path.name}: fragment {ifrag} orbitals hold "
                f"{occ[window].sum():.3f} electrons, expected {nelec}"
            )

    # Loewdin orthonormalization, C (C^T S C)^(-1/2).
    values, vectors = np.linalg.eigh(mo.T @ ovlp @ mo)
    mo = mo @ (vectors * values**-0.5) @ vectors.T

    mo = _enlarge_fragments(mol, state, mo, ncore, bounds, path.name)
    _check_fragment_localization(mol, state, mo, path.name)
    return mo


def _enlarge_fragments(mol, state, mo, ncore, bounds, name) -> np.ndarray:
    """Grow each fragment from the file's active space to ``settings.NCAS_SUB``.

    A fragment that needs ``d`` more electron pairs and ``v`` more empty
    orbitals takes the ``d`` core and ``v`` virtual orbitals with the most
    overlap with its ``settings.ACTIVE_REFERENCE`` (rotations within the core
    and within the virtuals, which leave the core density unchanged). The
    selection must be clear-cut: each chosen orbital's overlap above 0.5 and
    the next one's below.

    Returns:
        The orbitals ``(core, active A, active B, virtual)`` for NCAS_SUB.
    """
    spec = state_settings(state)
    log = logger.new_logger(mol, logger.INFO)
    core, virt = mo[:, :ncore], mo[:, bounds[-1] :]
    blocks = []
    for ifrag, (ncas, (na, nb), reference) in enumerate(
        zip(settings.NCAS_SUB, spec["nelecas_sub"], settings.ACTIVE_REFERENCE)
    ):
        block = mo[:, bounds[ifrag] : bounds[ifrag + 1]]
        extra_e = na + nb - settings.MOLDEN_NELEC_SUB[ifrag]
        extra_o = ncas - settings.MOLDEN_NCAS_SUB[ifrag]
        ndocc, nvirt = extra_e // 2, extra_o - extra_e // 2
        if extra_e % 2 or ndocc < 0 or nvirt < 0:
            raise ValueError(
                f"{name}: cannot grow fragment {ifrag} from "
                f"({settings.MOLDEN_NELEC_SUB[ifrag]}e,"
                f"{settings.MOLDEN_NCAS_SUB[ifrag]}o) to ({na + nb}e,{ncas}o)"
            )
        if ndocc or nvirt:
            projector = reference_projector(mol, reference)
            values_d, vectors_d = _overlap_spectrum(core, projector)
            values_v, vectors_v = _overlap_spectrum(virt, projector)
            log.info(
                "fragment %d: adding %d core orbitals, overlaps %s (next %s), "
                "and %d virtual orbitals, overlaps %s (next %s)",
                ifrag,
                ndocc,
                np.round(values_d[:ndocc], 3).tolist(),
                np.round(values_d[ndocc : ndocc + 1], 3).tolist(),
                nvirt,
                np.round(values_v[:nvirt], 3).tolist(),
                np.round(values_v[nvirt : nvirt + 1], 3).tolist(),
            )
            for kind, vals, n in (
                ("core", values_d, ndocc),
                ("virtual", values_v, nvirt),
            ):
                if (n and vals[n - 1] < 0.5) or (len(vals) > n and vals[n] > 0.5):
                    raise ValueError(
                        f"{name}: no clear choice of {n} {kind} orbitals for "
                        f"fragment {ifrag} (overlaps {np.round(vals[: n + 1], 3).tolist()})"
                    )
            block = np.hstack(
                [block, core @ vectors_d[:, :ndocc], virt @ vectors_v[:, :nvirt]]
            )
            core, virt = core @ vectors_d[:, ndocc:], virt @ vectors_v[:, nvirt:]
        blocks.append(block)
    return np.hstack([core, *blocks, virt])


def _check_fragment_localization(mol, state, mo, name) -> None:
    """Each active orbital must sit mostly on its own fragment's FRAG_AOS."""
    spec = state_settings(state)
    ncore = (mol.nelectron - sum(sum(n) for n in spec["nelecas_sub"])) // 2
    bounds = np.cumsum([ncore, *settings.NCAS_SUB])
    ovlp = mol.intor_symmetric("int1e_ovlp")
    for ifrag in range(settings.NFRAGS):
        window = mo[:, bounds[ifrag] : bounds[ifrag + 1]]
        sc = ovlp @ window
        weights = [(window[aos] * sc[aos]).sum(axis=0) for aos in settings.FRAG_AOS]
        own = weights[ifrag]
        if own.min() < 0.5 or any(
            (own <= w).any() for j, w in enumerate(weights) if j != ifrag
        ):
            raise ValueError(
                f"{name}: fragment {ifrag} orbitals are not localized on "
                f"settings.FRAG_AOS[{ifrag}] (weights {np.round(own, 3).tolist()})"
            )


def build_las(mf: scf.hf.RHF, state: str):
    """PySCF-Forge's RDM-based LASSCF for ``state``; density-fitted because ``mf`` is."""
    spec = state_settings(state)
    las = LASSCF(mf, settings.NCAS_SUB, spec["nelecas_sub"], spin_sub=spec["spin_sub"])
    las.max_memory = settings.MAX_MEMORY
    return las


def build_problem(state: str, chkfile: str | os.PathLike | None = None) -> Problem:
    """Build the molecule, its mean field and the LAS object.

    Args:
        state: ``"3et"`` or ``"1et"``; see ``settings.STATES``.
        chkfile: Where the mean field is cached; see :func:`build_mean_field`.

    Returns:
        The problem.
    """
    mol = build_molecule()
    check_fragment_aos(mol)
    mf = build_mean_field(mol, chkfile)
    return Problem(mol=mol, mf=mf, las=build_las(mf, state), state=state)


def las_from_run(run) -> Problem:
    """:func:`build_problem` with the run's state and cached mean field.

    Every worker calls this: the records carry orbitals and RDMs, not the PySCF
    and PySCF-Forge objects that interpret them.
    """
    return build_problem(run.read_params()["state"], run.mean_field())


def write_problem_record(run, problem: Problem) -> dict:
    """Write ``problem.json`` if absent, else check the run's against this build.

    Returns:
        The record on file.

    Raises:
        ValueError: If a record is already there and differs, which means the
            run directory was started from different code or settings.
    """
    path = run.problem()
    record = problem.record()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != record:
            differing = sorted(
                key
                for key in set(stored) | set(record)
                if stored.get(key) != record.get(key)
            )
            raise ValueError(
                f"{path} was written for a different problem; these differ: "
                f"{', '.join(differing)}"
            )
        return stored
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return record


def prepare_fragment(fragment: Fragment) -> QuantumCircuit:
    """Prepare this example's CCSD-initialized LUCJ state in the sampling basis.

    This is ``docs/lassqd.ipynb``'s builder, unchanged: one LUCJ layer from the compressed
    double factorization of CCSD amplitudes, with nearest-neighbour same-spin
    interactions and opposite-spin pairs ``(p, p)`` for ``p = 0, 4, ...``.

    Args:
        fragment: The captured fragment, whose ``h1`` and ``h2`` are in its
            sampling basis.

    Returns:
        An unmeasured ``2 * fragment.norb``-qubit circuit with alpha orbitals on
        qubits ``0..norb-1``, in native ffsim gates.
    """
    norb, nelec = fragment.norb, fragment.nelec
    ccsd = cc.CCSD(fragment.rohf())
    ccsd.max_memory = settings.MAX_MEMORY
    ccsd.verbose = 0
    ccsd.kernel()

    interaction_pairs = (
        [(p, p + 1) for p in range(norb - 1)],  # alpha-alpha
        [(p, p) for p in range(0, norb, settings.ALPHA_BETA_STRIDE)],  # alpha-beta
        [(p, p + 1) for p in range(norb - 1)],  # beta-beta
    )
    ucj_op = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
        ccsd.t2,
        t1=ccsd.t1,
        n_reps=settings.N_REPS,
        interaction_pairs=interaction_pairs,
        optimize=True,
    )
    circuit = QuantumCircuit(2 * norb)
    # Alpha orbitals precede beta orbitals, as required by FragmentSQD.
    circuit.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), circuit.qubits)
    circuit.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(ucj_op), circuit.qubits)
    return circuit


def transpile_for_target(circuit: QuantumCircuit, target, config: dict | None = None):
    """Compile ``circuit`` onto a backend ``target``: layout, routing and ISA.

    The signature is the ``(circuit, target, config)`` one that QCSC calls an
    application's ``transpiler`` hook with, and ``config`` holds only JSON-safe
    preset options, because only JSON crosses QCSC's compilation boundary. This
    example's prepare worker calls the function; adopting QRMI's Slurm path,
    where the backend ``Target`` exists only on the sampling node, means naming
    it in a ``"module:function"`` string instead.

    Args:
        circuit: A measured circuit, with native ffsim gates unless
            ``config["pre_init"]`` is false.
        target: The backend's ``qiskit.transpiler.Target``.
        config: ``optimization_level``, ``initial_layout`` as a list of physical
            qubit indices, and ``pre_init``, which runs ffsim's pre-init stage.
            On the QRMI path set it to false: the host-side ``prepare`` hook has
            already removed the ffsim gates, and the node has no ffsim.

    Returns:
        The compiled circuit.
    """
    config = dict(config or {})
    pass_manager = generate_preset_pass_manager(
        target=target,
        optimization_level=config.get("optimization_level", 3),
        initial_layout=config.get("initial_layout"),
    )
    if config.get("pre_init", True):
        pass_manager.pre_init = ffsim.qiskit.PRE_INIT
    return pass_manager.run(circuit)


def pass_manager(
    transpile_target: str, config: dict | None = None
) -> PassManager | None:
    """The pass manager for a compilation target named in ``params.json``.

    ``build_circuits`` runs the result on the measured fragment circuits, and
    the transpiled circuits are what ``FragmentCircuits`` writes to QPY. QPY
    loads native ffsim gates as opaque gates, which no sampler can run, so every
    target except ``"native"`` has to remove them.

    Args:
        transpile_target: One of

            ``"backend:<name>"``
                Compile for that IBM backend through
                :func:`transpile_for_target`, giving the ISA circuits the
                ``QCSCSamplerV2`` path needs. Requires Runtime credentials
                wherever the prepare stage runs.
            ``"unmapped"``
                Standard gates on virtual qubits, with no coupling map and so no
                layout or routing. This is what Aer runs, and what QRMI's
                node-side transpiler expects.
            ``"native"``
                No pass manager. Only ``serial.py --inline-circuits`` can use
                it, because the circuits then never go through QPY.

        config: Options for the target; see :func:`transpile_for_target`.

    Returns:
        The pass manager, or None for ``"native"``.

    Raises:
        ValueError: If the target is not one of the above.
    """
    config = dict(config or {})
    if transpile_target == "native":
        return None
    if transpile_target == "unmapped":
        unmapped = generate_preset_pass_manager(
            optimization_level=0,
            basis_gates=list(config.get("basis_gates", UNMAPPED_BASIS_GATES)),
        )
        if config.get("pre_init", True):
            unmapped.pre_init = ffsim.qiskit.PRE_INIT
        return unmapped
    if transpile_target.startswith("backend:"):
        from qiskit_ibm_runtime import QiskitRuntimeService

        backend = QiskitRuntimeService().backend(transpile_target.split(":", 1)[1])
        return _TargetPassManager(backend.target, config)
    raise ValueError(
        f"unknown transpile_target {transpile_target!r}: expected 'unmapped', "
        "'native' or 'backend:<name>'"
    )


class _TargetPassManager(PassManager):
    """Adapts :func:`transpile_for_target` to ``build_circuits``' pass manager.

    Keeping the backend branch behind the hook's three-argument function is the
    point; this wrapper only lets ``build_circuits`` call it.
    """

    def __init__(self, target, config: dict | None = None) -> None:
        super().__init__()
        self.target = target
        self.config = dict(config or {})

    def run(self, circuits, *args, **kwargs):
        if isinstance(circuits, QuantumCircuit):
            return transpile_for_target(circuits, self.target, self.config)
        return [transpile_for_target(c, self.target, self.config) for c in circuits]


def classical_reference(problem: Problem) -> float:
    """Classical LASSCF with PySCF-Forge's exact fragment solvers, from the same orbitals.

    Uses a separate LAS object so the run's own ``las`` is untouched.

    Returns:
        The total energy.

    Raises:
        RuntimeError: If the reference does not converge.
    """
    reference = build_las(problem.mf, problem.state)
    reference.kernel(problem.mo_initial.copy())
    if not reference.converged:
        raise RuntimeError("the classical LASSCF reference did not converge")
    return float(reference.e_tot)
