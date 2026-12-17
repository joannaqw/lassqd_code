# (C) Copyright IBM and The University of Chicago 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import itertools

import pytest
from pyscf import gto, scf
from qiskit import QuantumCircuit
from qiskit.primitives import (
    BaseSamplerV2,
    BitArray,
    DataBin,
    PrimitiveJob,
    PrimitiveResult,
    SamplerPubResult,
)

from lassqd import LASSCF, Fragment


def full_counts(norb, nelec, count=10):
    """Counts containing every determinant with ``nelec`` electrons, so SQD spans
    the whole fragment space and is exact. Alpha is the right half of each key."""
    counts = {}
    for occ_a in itertools.combinations(range(norb), nelec[0]):
        for occ_b in itertools.combinations(range(norb), nelec[1]):
            bits = ["0"] * (2 * norb)
            for p in occ_a:
                bits[2 * norb - 1 - p] = "1"
            for p in occ_b:
                bits[norb - 1 - p] = "1"
            counts["".join(bits)] = count
    return counts


class FullSpaceSampler(BaseSamplerV2):
    """Stand-in for a quantum sampler: ignores the circuit's gates and puts
    full-space counts in each fragment's classical register."""

    def __init__(self, las):
        self.las = las

    def run(self, pubs, *, shots=None):
        (circuit,) = pubs
        data = DataBin(
            **{
                creg.name: BitArray.from_counts(full_counts(n, ne), num_bits=creg.size)
                for creg, n, ne in zip(
                    circuit.cregs, self.las.ncas_sub, self.las.nelecas_sub
                )
            }
        )
        job = PrimitiveJob(lambda: PrimitiveResult([SamplerPubResult(data)]))
        job._submit()
        return job


def solve_hamiltonian(
    solver, counts, norb, nelec, h0, h1s, h2, *, las_orbitals=None, ao_ovlp=None
):
    """Solve a fragment Hamiltonian, given in its LAS basis, with ``solver``."""
    fragment = Fragment.from_hamiltonian(
        norb, nelec, h0, h1s, h2, las_orbitals=las_orbitals
    )
    return solver.solve(fragment, counts, ao_ovlp=ao_ovlp)


def empty_circuit(fragment):
    return QuantumCircuit(2 * fragment.norb)


@pytest.fixture
def h4():
    """Two closed-shell H2 fragments, (2e, 2o) each, in 6-31G."""
    mol = gto.M(
        atom="H 0 0 0; H 0.8 0 0; H 3.0 0 0; H 3.8 0 0", basis="6-31g", verbose=0
    )
    mf = scf.RHF(mol).run()
    las = LASSCF(mf, (2, 2), ((1, 1), (1, 1)), spin_sub=(1, 1))
    mo = las.localize_init_guess(([0, 1], [2, 3]), las.sort_mo([1, 2, 3, 4]))
    return mf, las, mo


@pytest.fixture
def h6():
    """Two H3 fragments with opposite spin polarization, ((2,1),(1,2)), like FeFe's
    ((4,2),(2,4))."""
    mol = gto.M(
        atom="H 0 0 0; H 0.9 0 0; H 1.8 0 0; H 4.0 0 0; H 4.9 0 0; H 5.8 0 0",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    las = LASSCF(mf, (3, 3), ((2, 1), (1, 2)), spin_sub=(2, 2))
    mo = las.localize_init_guess(([0, 1, 2], [3, 4, 5]), mf.mo_coeff)
    return mf, las, mo
