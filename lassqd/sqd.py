# (C) Copyright IBM and The University of Chicago 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Sample-based quantum diagonalization of LAS fragments.

:class:`FragmentSQD` solves a :class:`lassqd.records.Fragment` on its measured
counts in three parts, so that an MPI job can run them on the right ranks:

1. :meth:`FragmentSQD.prepare` (rank 0) maps carryover onto the fragment's
   sampling basis and resolves the SQD arguments into :class:`SQDInputs`;
2. :meth:`SQDInputs.run` calls
   :func:`qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian`, which every
   rank of a collective solve enters with equal inputs;
3. :meth:`FragmentSQD.finalize` (rank 0) rotates the RDMs to the LAS basis and
   records the next :class:`lassqd.records.SQDState`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit.primitives import BitArray
from qiskit_addon_sqd.fermion import (
    SCIResult,
    StandardPolicy,
    diagonalize_fermionic_hamiltonian,
)
from scipy.optimize import linear_sum_assignment

from lassqd.records import Fragment, FragmentResult, SQDState

# Largest deviation of ``C.T @ C`` from the identity accepted without an overlap.
ORTHONORMAL_ATOL = 1e-8


def permute_carryover(
    strings_a: np.ndarray, strings_b: np.ndarray, overlap: np.ndarray, norb: int
) -> tuple[np.ndarray, np.ndarray]:
    """Map carried-over determinant strings onto a new orbital basis.

    Each new orbital takes the occupation of one old orbital, matched one to one
    so that electron numbers are preserved. Normally each new orbital is matched
    to the old orbital it overlaps most. If two new orbitals overlap the same old
    orbital most, the matching instead maximizes the total ``|overlap|``.

    Args:
        strings_a: Alpha determinant strings in the old basis, as integers.
        strings_b: Beta determinant strings in the old basis, as integers.
        overlap: ``overlap[p, q]`` is the overlap of new orbital ``p`` with old
            orbital ``q``, shape ``(norb, norb)``.
        norb: Number of orbitals.

    Returns:
        Unique ``(strings_a, strings_b)`` in the new basis.

    Raises:
        ValueError: If ``norb`` is 64 or more, beyond 64-bit integer strings.
    """
    if norb >= 64:
        raise ValueError(
            f"carryover supports at most 63 orbitals in 64-bit strings, got {norb}"
        )
    magnitude = np.abs(overlap)
    rho = np.argmax(magnitude, axis=1)
    if len(set(rho.tolist())) < norb:
        _, rho = linear_sum_assignment(magnitude, maximize=True)
    # Bit p of a new string is bit rho[p] of the old string.
    weights = 1 << np.arange(norb)
    return tuple(
        np.unique(((strings[:, None] >> rho) & 1) @ weights)
        for strings in (strings_a, strings_b)
    )


@dataclass
class SQDInputs:
    """The arguments of one SQD call, from :meth:`FragmentSQD.prepare`.

    Attributes:
        one_body_tensor: Alpha one-electron integrals in the sampling basis.
        two_body_tensor: Two-electron integrals in the sampling basis.
        bit_array: The fragment's measurements.
        samples_per_batch: Samples drawn for each batch.
        norb: Number of fragment orbitals.
        nelec: ``(neleca, nelecb)``.
        options: Keyword arguments of
            :func:`qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian`,
            with ``policy`` always set, carryover merged into
            ``include_configurations`` and ``seed`` set to the generator for this
            solve.
        state: The solver state the inputs were prepared from.
        carryover_orbitals: AO coefficients of the sampling basis, recorded with
            the new carryover strings; None if carryover is disabled.
    """

    one_body_tensor: np.ndarray
    two_body_tensor: np.ndarray
    bit_array: BitArray
    samples_per_batch: int
    norb: int
    nelec: tuple[int, int]
    options: dict[str, Any]
    state: SQDState
    carryover_orbitals: np.ndarray | None

    @property
    def rng(self) -> np.random.Generator:
        """The generator SQD draws from; it advances during :meth:`run`."""
        return self.options["seed"]

    def run(self) -> SCIResult:
        """Run configuration recovery and diagonalization; returns the best batch."""
        return diagonalize_fermionic_hamiltonian(
            self.one_body_tensor,
            self.two_body_tensor,
            self.bit_array,
            self.samples_per_batch,
            self.norb,
            self.nelec,
            **self.options,
        )


class FragmentSQD:
    """SQD solver for one LAS fragment.

    Each solve runs up to ``max_iterations`` rounds of self-consistent
    configuration recovery in the fragment's sampling basis, with
    ``num_batches`` subsampled batches per round, using the addon's
    :func:`qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian`. The
    addon's ``policy`` option decides which result each round reports: the
    default :class:`qiskit_addon_sqd.fermion.StandardPolicy` reports the
    lowest-energy batch, while :class:`qiskit_addon_sqd.trim.TrimPolicy` screens
    the batches and reports one diagonalization of their merged survivors.
    Recovery uses the reported result's occupancies from the preceding round. The
    returned energy, RDMs and carryover strings all come from the lowest-energy
    reported result across all rounds. Only the alpha one-electron Hamiltonian is
    used.

    Carryover (enabled by default): the policy selects determinant strings that
    are added to every batch of the next round, and of the next solve, after being
    mapped onto that solve's sampling basis with :func:`permute_carryover`. The
    bases are compared in the AO basis, using the fragment's LAS orbitals and the
    AO overlap. Without a ``policy``, ``carryover_threshold`` configures the
    default policy, and ``carryover_threshold=None`` or ``np.inf`` disables
    carryover; a ``policy`` chooses its own carryover.

    The solver's continuation state, the random generator and the carryover
    strings with their basis, is ``solver.state``, a
    :class:`lassqd.records.SQDState`. :meth:`solve` replaces it only when a solve
    succeeds; assign an earlier state to repeat a solve.

    Args:
        samples_per_batch: Samples drawn for each batch.
        seed: Seed of the random generator, or a generator to spawn an
            independent child stream from; solvers given the same generator get
            different streams. Each solve continues the stream where the previous
            one ended.
        sci_solver: Batch solver passed to the addon, accepting
            ``(ci_strings, h1, h2, norb, nelec)`` and returning a list of
            ``SCIResult``; None uses the addon's ``solve_sci_batch``. Configure spin
            constraints and Davidson settings here, for example
            ``functools.partial(solve_sci_batch, spin_sq=2, tol=1e-12)``.
        callback: ``callback(results)`` passed to the addon, receiving each
            iteration's list of ``SCIResult`` objects, with energies excluding
            ``h0`` and states in the sampling basis.
        **options: Numerical options of
            :func:`qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian`,
            using the addon's names and defaults, including early stopping,
            carryover and ``policy``, for example ``policy=TrimPolicy()``.
            Stored in ``solver.options`` and editable between solves.
            ``include_configurations`` and ``initial_occupancies`` use the
            current sampling basis. Included configurations are merged with
            carryover before the addon's ``max_dim`` truncation.
    """

    def __init__(
        self,
        samples_per_batch: int,
        *,
        seed: int | np.random.Generator | None = None,
        sci_solver: Callable[..., list[SCIResult]] | None = None,
        callback: Callable[[list[SCIResult]], None] | None = None,
        **options: Any,
    ) -> None:
        self.samples_per_batch = samples_per_batch
        self.sci_solver = sci_solver
        self.callback = callback
        self.options = options
        self.state = SQDState.from_seed(seed)

    def solve(
        self,
        fragment: Fragment,
        counts: Mapping[str, int],
        *,
        ao_ovlp: np.ndarray | None = None,
    ) -> FragmentResult:
        """Solve ``fragment`` on ``counts`` and advance ``self.state``.

        Args:
            fragment: The fragment problem.
            counts: The fragment's measured counts. The right half of each key
                holds the alpha occupations.
            ao_ovlp: AO overlap matrix, used to map carryover between bases, such
                as ``embedding.ao_ovlp``. None is allowed only if the fragment's
                orbitals are orthonormal without an overlap, or carryover is
                disabled.

        Returns:
            The fragment energy and LAS-basis RDMs of the lowest-energy batch.

        Raises:
            ValueError: If carryover is enabled, ``ao_ovlp`` is None and the
                fragment's orbitals are not orthonormal without an overlap.
        """
        result, self.state = self.step(fragment, counts, self.state, ao_ovlp=ao_ovlp)
        return result

    def step(
        self,
        fragment: Fragment,
        counts: Mapping[str, int],
        state: SQDState,
        *,
        ao_ovlp: np.ndarray | None = None,
    ) -> tuple[FragmentResult, SQDState]:
        """Solve ``fragment`` from ``state`` without changing ``self.state``.

        Arguments and errors are those of :meth:`solve`.

        Returns:
            The result and the state for the next solve.
        """
        inputs = self.prepare(fragment, counts, state, ao_ovlp=ao_ovlp)
        return self.finalize(fragment, inputs, inputs.run())

    def prepare(
        self,
        fragment: Fragment,
        counts: Mapping[str, int],
        state: SQDState,
        *,
        ao_ovlp: np.ndarray | None = None,
    ) -> SQDInputs:
        """Resolve the SQD arguments for ``fragment``: the rank-0 setup of a solve.

        Resolves the subspace policy, maps the carryover strings of ``state``
        onto the fragment's sampling basis, merges them with
        ``include_configurations``, and creates the generator from ``state``.
        Arguments and errors are those of :meth:`solve`, and:

        Raises:
            ValueError: If both ``policy`` and ``carryover_threshold`` are set.
        """
        norb = fragment.norb
        options = dict(self.options)
        carryover = True
        if options.get("policy") is None:
            # The default policy, configured by carryover_threshold, where None
            # disables carryover.
            policy = StandardPolicy()
            if "carryover_threshold" in options:
                carryover_threshold = options.pop("carryover_threshold")
                if carryover_threshold is None:
                    carryover_threshold = np.inf
                carryover = carryover_threshold != np.inf
                policy = StandardPolicy(carryover_threshold=carryover_threshold)
            options["policy"] = policy
        elif "carryover_threshold" in options:
            # Even None, which the addon accepts with a policy, but which here
            # would read as disabling carryover.
            raise ValueError(
                "carryover_threshold configures the default policy only; set the "
                "carryover of a policy on the policy itself"
            )
        carryover_orbitals = None
        if carryover:
            carryover_orbitals = fragment.sampling_orbitals
            if ao_ovlp is None:
                ao_ovlp = np.eye(len(carryover_orbitals))
                _check_orthonormal(carryover_orbitals, fragment.index)
            options["include_configurations"] = _include_carryover(
                state,
                carryover_orbitals,
                ao_ovlp,
                norb,
                options.get("include_configurations"),
            )
        options["sci_solver"] = self.sci_solver
        options["callback"] = self.callback
        options["seed"] = state.rng()
        return SQDInputs(
            # Writable copies: batch solvers, such as Cython code, may need them.
            one_body_tensor=np.array(fragment.h1),
            two_body_tensor=np.array(fragment.h2),
            bit_array=BitArray.from_counts(counts, num_bits=2 * norb),
            samples_per_batch=self.samples_per_batch,
            norb=norb,
            nelec=fragment.nelec,
            options=options,
            state=state,
            carryover_orbitals=carryover_orbitals,
        )

    def finalize(
        self, fragment: Fragment, inputs: SQDInputs, best: SCIResult
    ) -> tuple[FragmentResult, SQDState]:
        """Build the result and next state from SQD's best batch: rank-0 work.

        Returns:
            The fragment energy including ``h0`` with LAS-basis RDMs, and the state
            for the next solve.
        """
        if inputs.carryover_orbitals is not None:
            carryover_strings = inputs.options["policy"].select_carryover(
                best, symmetrize_spin=inputs.options.get("symmetrize_spin", False)
            )
            carryover_orbitals = inputs.carryover_orbitals
        else:
            carryover_strings = inputs.state.carryover_strings
            carryover_orbitals = inputs.state.carryover_orbitals
        rdm2 = best.rdm2
        if rdm2 is None:
            rdm2 = best.sci_state.rdm(rank=2, spin_summed=True)
        dm1s, dm2 = fragment.rdms_to_las(best.sci_state.rdm(rank=1), rdm2)
        sci_state = best.sci_state
        result = FragmentResult(
            e_tot=best.energy + fragment.h0,
            dm1s=dm1s,
            dm2=dm2,
            amplitudes=sci_state.amplitudes,
            ci_strs_a=sci_state.ci_strs_a,
            ci_strs_b=sci_state.ci_strs_b,
            norb=fragment.norb,
            nelec=fragment.nelec,
            fragment_digest=fragment.digest(),
        )
        state = SQDState(
            inputs.rng.bit_generator.state, carryover_strings, carryover_orbitals
        )
        return result, state


def _check_orthonormal(orbitals: np.ndarray, index: int) -> None:
    """Raise ValueError unless ``orbitals`` are orthonormal without an overlap."""
    gram = orbitals.T @ orbitals
    if not np.allclose(gram, np.eye(len(gram)), rtol=0, atol=ORTHONORMAL_ATOL):
        raise ValueError(
            f"fragment {index}: its orbitals are not orthonormal without an AO "
            "overlap, so carryover needs one; pass ao_ovlp=embedding.ao_ovlp or "
            "solve with lassqd.solve_fragments"
        )


def _include_carryover(
    state: SQDState,
    orbitals: np.ndarray,
    ao_ovlp: np.ndarray,
    norb: int,
    include: list[int]
    | np.ndarray
    | tuple[list[int] | np.ndarray, list[int] | np.ndarray]
    | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map the carried strings onto ``orbitals`` and merge explicit strings."""
    # Compare in the AO basis: LASSCF re-canonicalizes the LAS orbitals between
    # solves.
    if state.carryover_strings is None:
        empty = np.array([], dtype=np.int64)
        strings = (empty, empty)
    else:
        strings = permute_carryover(
            *state.carryover_strings,
            orbitals.T @ ao_ovlp @ state.carryover_orbitals,
            norb,
        )
    if include is None:
        return strings
    include_a, include_b = include if isinstance(include, tuple) else (include, include)
    return np.union1d(include_a, strings[0]), np.union1d(include_b, strings[1])
