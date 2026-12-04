"""Cyclic Fourier sectors and permutation representation blocks used for Tables III and IV."""
import functools
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

DTYPE_NP = np.complex128
LOCAL_MATS = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
              "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1]),
              "P": np.array([[0, 1], [0, 0]]), "M": np.array([[0, 0], [1, 0]])}
LOCAL_MATS["JZ"] = LOCAL_MATS["Z"] / 2


@dataclass
class SpinBlock:
    j: float
    spin_dim: int
    multiplicity: int
    basis: np.ndarray


def int_to_bits(index: int, n: int) -> tuple[int, ...]:
    return tuple((index >> (n - 1 - pos)) & 1 for pos in range(n))


def bits_to_int(bits: Iterable[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


@functools.lru_cache(maxsize=None)
def operator_word(symbols: tuple[str, ...]) -> np.ndarray:
    mat = LOCAL_MATS[symbols[0]]
    for symbol in symbols[1:]:
        mat = np.kron(mat, LOCAL_MATS[symbol])
    return np.asarray(mat, dtype=DTYPE_NP)


def local_operator_on_site(symbol: str, site: int, n: int) -> np.ndarray:
    word = ["I"] * n
    word[site - 1] = symbol
    return operator_word(tuple(word)).copy()


@functools.lru_cache(maxsize=None)
def permutation_matrix(n: int, perm: tuple[int, ...]) -> np.ndarray:
    dim = 2**n
    out = np.zeros((dim, dim), dtype=DTYPE_NP)
    for basis_index in range(dim):
        bits = int_to_bits(basis_index, n)
        image = tuple(bits[perm[pos]] for pos in range(n))
        image_index = bits_to_int(image)
        out[image_index, basis_index] = 1.0
    return out


@functools.lru_cache(maxsize=None)
def cyclic_shift_matrix(n: int) -> np.ndarray:
    perm = (n - 1,) + tuple(range(n - 1))
    return permutation_matrix(n, perm)


def adjacent_swap_generators(n: int) -> list[np.ndarray]:
    generators: list[np.ndarray] = []
    for index in range(n - 1):
        perm = list(range(n))
        perm[index], perm[index + 1] = perm[index + 1], perm[index]
        generators.append(permutation_matrix(n, tuple(perm)))
    return generators


def projector_basis(projector: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    hermitian = 0.5 * (projector + projector.conj().T)
    evals, evecs = np.linalg.eigh(hermitian)
    keep = evals > threshold
    if not np.any(keep):
        return np.zeros((projector.shape[0], 0), dtype=DTYPE_NP)
    basis = evecs[:, keep]
    basis, _ = np.linalg.qr(basis)
    return np.asarray(basis, dtype=DTYPE_NP)


@functools.lru_cache(maxsize=None)
def cyclic_sector_bases(n: int) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    shift = cyclic_shift_matrix(n)
    omega = np.exp(2.0j * np.pi / n)
    dim = 2**n
    powers = [np.eye(dim, dtype=DTYPE_NP)]
    for _ in range(1, n):
        powers.append(powers[-1] @ shift)
    bases: list[np.ndarray] = []
    for ell in range(n):
        projector = sum((omega ** (-ell * power)) * powers[power] for power in range(n)) / n
        bases.append(projector_basis(projector))
    return shift, tuple(bases)


def collective_spin_operators(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dim = 2**n
    j_plus = np.zeros((dim, dim), dtype=DTYPE_NP)
    j_minus = np.zeros((dim, dim), dtype=DTYPE_NP)
    j_z = np.zeros((dim, dim), dtype=DTYPE_NP)
    for site in range(1, n + 1):
        j_plus += local_operator_on_site("P", site, n)
        j_minus += local_operator_on_site("M", site, n)
        j_z += local_operator_on_site("JZ", site, n)
    j2 = j_z @ j_z + 0.5 * (j_plus @ j_minus + j_minus @ j_plus)
    return j_plus, j_minus, j_z, j2


@functools.lru_cache(maxsize=None)
def spin_blocks(n: int) -> tuple[SpinBlock, ...]:
    _, j_minus, j_z, j2 = collective_spin_operators(n)
    evals, evecs = np.linalg.eigh(0.5 * (j2 + j2.conj().T))
    possible_j = [n / 2.0 - step for step in range(n // 2 + 1)]
    blocks: list[SpinBlock] = []
    tol = 1e-8
    for j in possible_j:
        target = j * (j + 1.0)
        mask = np.abs(evals - target) < 1e-7
        if not np.any(mask):
            continue
        eig_basis = evecs[:, mask]
        projector_j = eig_basis @ eig_basis.conj().T
        jz_reduced = eig_basis.conj().T @ j_z @ eig_basis
        jz_reduced = 0.5 * (jz_reduced + jz_reduced.conj().T)
        mz_vals, mz_vecs = np.linalg.eigh(jz_reduced)
        high_mask = np.abs(mz_vals - j) < 1e-7
        if not np.any(high_mask):
            continue
        high_basis = eig_basis @ mz_vecs[:, high_mask]
        high_basis, _ = np.linalg.qr(high_basis)
        multiplicity = high_basis.shape[1]
        spin_dim = int(round(2 * j + 1))
        chains: list[list[np.ndarray]] = []
        for alpha in range(multiplicity):
            state = high_basis[:, alpha]
            # Fix the gauge once on the highest-weight vector, then propagate it
            # through the lowering ladder. Rephasing every level independently
            # breaks the exact M_j ⊗ R_j tensor-product structure that the
            # projector-level S_n parameterization relies on.
            pivot = int(np.argmax(np.abs(state)))
            phase = state[pivot]
            if abs(phase) > tol:
                state = state * np.exp(-1.0j * np.angle(phase))
            m_value = j
            chain: list[np.ndarray] = []
            for level in range(spin_dim):
                state = projector_j @ state
                norm = np.linalg.norm(state)
                if norm < tol:
                    raise RuntimeError(f"Numerical breakdown while building spin block j={j}")
                state = state / norm
                chain.append(np.asarray(state, dtype=DTYPE_NP))
                if level == spin_dim - 1:
                    break
                coeff = math.sqrt((j + m_value) * (j - m_value + 1.0))
                state = projector_j @ (j_minus @ state) / coeff
                m_value -= 1.0
            chains.append(chain)
        columns: list[np.ndarray] = []
        # Use multiplicity-major ordering so that, in this basis, the
        # permutation action has the exact form pi_j ⊗ I_{R_j}. The commutant
        # projector parameterization then becomes I_{M_j} ⊗ P_j.
        for alpha in range(multiplicity):
            for level in range(spin_dim):
                columns.append(chains[alpha][level])
        basis = np.column_stack(columns)
        error = np.linalg.norm(basis.conj().T @ basis - np.eye(basis.shape[1]))
        if error > 1e-6:
            raise RuntimeError(
                f"Spin block basis lost orthogonality for n={n}, j={j}, error={error:.3e}"
            )
        blocks.append(SpinBlock(j=j, spin_dim=spin_dim, multiplicity=multiplicity, basis=basis))
    return tuple(blocks)


def fully_symmetric_basis(n: int) -> np.ndarray:
    top_block = max(spin_blocks(n), key=lambda block: block.j)
    if top_block.multiplicity != 1:
        raise RuntimeError(f"Expected multiplicity 1 for the fully symmetric block, got {top_block}")
    return top_block.basis


def enumerate_rank_allocations(total_rank: int, capacities: list[int]) -> list[tuple[int, ...]]:
    allocations: list[tuple[int, ...]] = []

    def recurse(index: int, remaining: int, prefix: list[int]) -> None:
        if index == len(capacities):
            if remaining == 0:
                allocations.append(tuple(prefix))
            return
        cap = min(capacities[index], remaining)
        for value in range(cap + 1):
            prefix.append(value)
            recurse(index + 1, remaining - value, prefix)
            prefix.pop()

    recurse(0, total_rank, [])
    allocations.sort(key=lambda item: (sum(1 for value in item if value > 0), item))
    return allocations


def enumerate_pi_allocations(total_rank: int, blocks: tuple[SpinBlock, ...]) -> list[tuple[int, ...]]:
    allocations: list[tuple[int, ...]] = []

    def recurse(index: int, remaining: int, prefix: list[int]) -> None:
        if index == len(blocks):
            if remaining == 0:
                allocations.append(tuple(prefix))
            return
        block = blocks[index]
        max_rank = min(block.spin_dim, remaining // block.multiplicity)
        for value in range(max_rank + 1):
            prefix.append(value)
            recurse(index + 1, remaining - value * block.multiplicity, prefix)
            prefix.pop()

    recurse(0, total_rank, [])
    allocations.sort(key=lambda item: (sum(1 for value in item if value > 0), item))
    return allocations
