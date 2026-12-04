#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JHRV full symmetry spectrum scanner.

Standalone numqi-based implementation of the symmetry framework used in
JHRVRPO.tex. The script supports:

1. Unconstrained Stiefel optimization.
2. Cyclic basis symmetry (state-level, +1 eigenspace).
3. Cyclic projector symmetry (projector-level, exact multi-sector blocks).
4. Permutation-invariant basis symmetry (state-level, fully symmetric block).
5. Permutation-invariant projector symmetry (projector-level, exact
   Schur-Weyl / total-spin block parameterization).

The main entry point reproduces the five spectrum columns in the paper table
around JHRVRPO.tex line 1363.
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

import numqi


os.environ.setdefault("MKL_NUM_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")
if torch.get_num_threads() != 12:
    torch.set_num_threads(12)


DTYPE_NP = np.complex128
DTYPE_TORCH = torch.complex128
REAL_DTYPE_TORCH = torch.float64

MODE_UNCONSTRAINED = "unconstrained"
MODE_CYCLIC_BASIS = "cyclic_basis"
MODE_CYCLIC_PROJECTOR = "cyclic_projector"
MODE_PI_BASIS = "pi_basis"
MODE_PI_PROJECTOR = "pi_projector"
ALL_MODES = (
    MODE_UNCONSTRAINED,
    MODE_CYCLIC_BASIS,
    MODE_CYCLIC_PROJECTOR,
    MODE_PI_BASIS,
    MODE_PI_PROJECTOR,
)


@dataclass(frozen=True)
class TableRow:
    r: int | None
    n: int
    k: int
    d: str

    @property
    def row_key(self) -> tuple[int | None, int, int, str]:
        return (self.r, self.n, self.k, self.d)

    @property
    def tag(self) -> str:
        r_tag = "-" if self.r is None else str(self.r)
        return f"r{r_tag}_n{self.n}_K{self.k}_d{self.d}"


@dataclass(frozen=True)
class NamedErrorSpec:
    name: str
    n: int
    k: int


@dataclass
class SpinBlock:
    j: float
    spin_dim: int
    multiplicity: int
    basis: np.ndarray


@dataclass
class Candidate:
    total_loss: float
    kl_offdiag: float
    kl_diag: float
    lambda_loss: float
    symmetry_loss: float
    lambda2: float
    residual: float
    sym_residual: float


@dataclass
class SearchConfig:
    penalty_kl: float = 10.0
    penalty_sym: float = 0.0
    constraint_threshold: float = 1e-12
    sym_threshold: float = 1e-12
    num_repeat: int = 16
    tol: float = 1e-15
    maxiter: int | None = None
    early_stop_threshold: float | None = 1e-14
    print_freq: int = 0
    scan_count: int = 0
    scan_lambda2_min: float = 0.0
    scan_lambda2_max: float = 5.0
    legacy_detect_backend: bool = True
    seed: int = 7


@dataclass
class IntervalResult:
    mode: str
    feasible: bool
    lambda_min: float | None
    lambda_max: float | None
    scanned_values: list[float]
    allocations_tested: int
    best_min_allocation: str | None
    best_max_allocation: str | None

    def as_numeric_string(self) -> str:
        if not self.feasible:
            return "empty"
        assert self.lambda_min is not None
        assert self.lambda_max is not None
        if abs(self.lambda_max - self.lambda_min) < 1e-6:
            return f"{{{self.lambda_min:.6f}}}"
        return f"[{self.lambda_min:.6f}, {self.lambda_max:.6f}]"


@dataclass
class ModeCandidate:
    allocation: str
    candidate: Candidate


@dataclass
class BranchSpec:
    allocation: str
    model: BaseSpectrumModel


@dataclass
class ModeBackendPlan:
    branches: list[BranchSpec]
    target_optimizer: str
    use_endpoint_pass: bool


PAPER_TABLE_ROWS = (
    TableRow(None, 4, 2, "2"),
    TableRow(None, 4, 3, "2"),
    TableRow(None, 4, 4, "2"),
    TableRow(None, 5, 2, "2"),
    TableRow(None, 5, 2, "asym"),
    TableRow(2, 5, 2, "asym"),
    TableRow(3, 5, 2, "asym"),
    TableRow(4, 5, 2, "asym"),
    TableRow(None, 5, 3, "2"),
    TableRow(2, 5, 3, "asym"),
    TableRow(None, 5, 4, "2"),
    TableRow(2, 5, 4, "asym"),
    TableRow(None, 5, 5, "2"),
    TableRow(None, 5, 6, "2"),
)


NAMED_ARTICLE_ERRORS = (
    NamedErrorSpec("E1_n3", 3, 2),
    NamedErrorSpec("E2_n3", 3, 2),
    NamedErrorSpec("E3_n3", 3, 2),
    NamedErrorSpec("E4_n3", 3, 2),
)


LOCAL_MATS = {
    "I": np.eye(2, dtype=DTYPE_NP),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=DTYPE_NP),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=DTYPE_NP),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=DTYPE_NP),
    "P": np.array([[0.0, 1.0], [0.0, 0.0]], dtype=DTYPE_NP),
    "M": np.array([[0.0, 0.0], [1.0, 0.0]], dtype=DTYPE_NP),
}
LOCAL_MATS["JZ"] = 0.5 * LOCAL_MATS["Z"]


# Reported values currently appearing in the manuscript. These are comparison
# targets for diagnostics only; they are not treated as a correctness oracle.
PAPER_TABLE_EXPECTED = {
    (None, 4, 2, "2"): dict.fromkeys(ALL_MODES, r"\{0\}"),
    (None, 4, 3, "2"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\{0\}",
        MODE_CYCLIC_PROJECTOR: r"\{0\}",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\{0\}",
    },
    (None, 4, 4, "2"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\emptyset",
        MODE_CYCLIC_PROJECTOR: r"\{0\}",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\{0\}",
    },
    (None, 5, 2, "2"): {
        MODE_UNCONSTRAINED: r"[0, 1]",
        MODE_CYCLIC_BASIS: r"[0, \approx 0.6482]",
        MODE_CYCLIC_PROJECTOR: r"[0, \approx 0.8055]",
        MODE_PI_BASIS: r"[0, \approx 0.5864]",
        MODE_PI_PROJECTOR: r"[0, \approx 0.5864]",
    },
    (None, 5, 2, "asym"): {
        MODE_UNCONSTRAINED: r"[0, \sqrt{1.25}]",
        MODE_CYCLIC_BASIS: r"[0, \sqrt{1.25}]",
        MODE_CYCLIC_PROJECTOR: r"[0, \sqrt{1.25}]",
        MODE_PI_BASIS: r"\{\sqrt{1.25}\}",
        MODE_PI_PROJECTOR: r"\{\sqrt{1.25}\}",
    },
    (2, 5, 2, "asym"): {
        MODE_UNCONSTRAINED: r"[0, \sqrt{3}]",
        MODE_CYCLIC_BASIS: r"[0, \sqrt{2.5}]",
        MODE_CYCLIC_PROJECTOR: r"[0, \sqrt{2.5}]",
        MODE_PI_BASIS: r"[\approx 0.5601, \sqrt{2.5}]",
        MODE_PI_PROJECTOR: r"[\approx 0.5601, \sqrt{2.5}]",
    },
    (3, 5, 2, "asym"): {
        MODE_UNCONSTRAINED: r"[0, 1]",
        MODE_CYCLIC_BASIS: r"[0, \approx 0.7085]",
        MODE_CYCLIC_PROJECTOR: r"[0, \approx 0.7085]",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\emptyset",
    },
    (4, 5, 2, "asym"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\{0\}",
        MODE_CYCLIC_PROJECTOR: r"\{0\}",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\emptyset",
    },
    (None, 5, 3, "2"): {
        MODE_UNCONSTRAINED: r"[0, 1]",
        MODE_CYCLIC_BASIS: r"\{\sqrt{0.2}\}",
        MODE_CYCLIC_PROJECTOR: r"[0, \approx 0.7572]",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\emptyset",
    },
    (2, 5, 3, "asym"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\emptyset",
        MODE_CYCLIC_PROJECTOR: r"\emptyset",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\emptyset",
    },
    (None, 5, 4, "2"): {
        MODE_UNCONSTRAINED: r"[0, 1]",
        MODE_CYCLIC_BASIS: r"\emptyset",
        MODE_CYCLIC_PROJECTOR: r"[0, \sqrt{0.2}]",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\{0\}",
    },
    (2, 5, 4, "asym"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\emptyset",
        MODE_CYCLIC_PROJECTOR: r"\emptyset",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\emptyset",
    },
    (None, 5, 5, "2"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\emptyset",
        MODE_CYCLIC_PROJECTOR: r"\{0\}",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\{0\}",
    },
    (None, 5, 6, "2"): {
        MODE_UNCONSTRAINED: r"\{0\}",
        MODE_CYCLIC_BASIS: r"\emptyset",
        MODE_CYCLIC_PROJECTOR: r"\{0\}",
        MODE_PI_BASIS: r"\emptyset",
        MODE_PI_PROJECTOR: r"\emptyset",
    },
}


def hash_seed(*items: object, base: int = 7) -> int:
    value = base
    for item in items:
        for ch in repr(item):
            value = (value * 1315423911 + ord(ch)) & 0x7FFFFFFF
    return int(value)


def int_to_bits(index: int, n: int) -> tuple[int, ...]:
    return tuple((index >> (n - 1 - pos)) & 1 for pos in range(n))


def bits_to_int(bits: Iterable[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def rotate_tuple(items: tuple[int, ...], shift: int = 1) -> tuple[int, ...]:
    size = len(items)
    shift %= size
    return items[-shift:] + items[:-shift] if shift else items


def orbit_indices(index: int, n: int) -> list[int]:
    seed = int_to_bits(index, n)
    seen: dict[tuple[int, ...], int] = {}
    current = seed
    step = 0
    while current not in seen:
        seen[current] = step
        step += 1
        current = rotate_tuple(current, 1)
    return [bits_to_int(bits) for bits, _ in sorted(seen.items(), key=lambda item: item[1])]


@functools.lru_cache(maxsize=None)
def legacy_cyclic_k0_embedding(n: int) -> np.ndarray:
    dim = 2**n
    representatives: set[int] = set()
    columns: list[np.ndarray] = []
    for basis_index in range(dim):
        orbit = orbit_indices(basis_index, n)
        representative = min(orbit)
        if representative in representatives:
            continue
        representatives.add(representative)
        column = np.zeros(dim, dtype=DTYPE_NP)
        amplitude = 1.0 / math.sqrt(len(orbit))
        for orbit_index in orbit:
            column[orbit_index] = amplitude
        columns.append(column)
    basis = np.stack(columns, axis=1)
    q, _ = np.linalg.qr(basis)
    return np.asarray(q, dtype=DTYPE_NP)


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


def operator_from_sites(n: int, mapping: dict[int, str]) -> np.ndarray:
    word = ["I"] * n
    for site, symbol in mapping.items():
        word[site - 1] = symbol
    return operator_word(tuple(word)).copy()


def label_from_sites(items: list[tuple[int, str]]) -> str:
    return "".join(f"{symbol}{site}" for site, symbol in items)


def pauli_product(n: int, items: list[tuple[int, str]]) -> tuple[str, np.ndarray]:
    return label_from_sites(items), operator_from_sites(n, dict(items))


def standard_single_qubit_error_set(n: int) -> list[tuple[str, np.ndarray]]:
    ops = [("I", operator_from_sites(n, {}))]
    for site in range(1, n + 1):
        ops.append((f"X{site}", local_operator_on_site("X", site, n)))
        ops.append((f"Y{site}", local_operator_on_site("Y", site, n)))
        ops.append((f"Z{site}", local_operator_on_site("Z", site, n)))
    return ops


def asym_hierarchy_error_set(n: int, r: int) -> list[tuple[str, np.ndarray]]:
    ops = [("I", operator_from_sites(n, {}))]
    for site in range(1, n + 1):
        ops.append((f"X{site}", local_operator_on_site("X", site, n)))
        ops.append((f"Y{site}", local_operator_on_site("Y", site, n)))
        ops.append((f"Z{site}", local_operator_on_site("Z", site, n)))
    for weight in range(2, min(r, n) + 1):
        for sites in combinations(range(1, n + 1), weight):
            ops.append(pauli_product(n, [(site, "Z") for site in sites]))
    return ops


def asym_mixed_error_set(n: int) -> list[tuple[str, np.ndarray]]:
    ops = [("I", operator_from_sites(n, {}))]
    for site in range(1, n + 1):
        ops.append((f"X{site}", local_operator_on_site("X", site, n)))
        ops.append((f"Y{site}", local_operator_on_site("Y", site, n)))
        ops.append((f"Z{site}", local_operator_on_site("Z", site, n)))
    for i, j in combinations(range(1, n + 1), 2):
        ops.append(pauli_product(n, [(i, "X"), (j, "X")]))
        ops.append(pauli_product(n, [(i, "Z"), (j, "Z")]))
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if i == j:
                continue
            ops.append(pauli_product(n, [(i, "X"), (j, "Z")]))
            ops.append(pauli_product(n, [(i, "Z"), (j, "X")]))
    return ops


def build_table_error_set(row: TableRow) -> list[tuple[str, np.ndarray]]:
    if row.d == "2":
        return standard_single_qubit_error_set(row.n)
    if row.d == "asym":
        if row.r is None:
            return asym_mixed_error_set(row.n)
        return asym_hierarchy_error_set(row.n, row.r)
    raise ValueError(f"Unsupported table row d={row.d!r}")


def build_named_article_error_set(spec: NamedErrorSpec) -> list[tuple[str, np.ndarray]]:
    n = spec.n
    ops = [("I", operator_from_sites(n, {}))]
    if spec.name == "E1_n3":
        for site in range(1, n + 1):
            ops.append((f"X{site}", local_operator_on_site("X", site, n)))
            ops.append((f"Z{site}", local_operator_on_site("Z", site, n)))
        return ops
    if spec.name == "E2_n3":
        for site in range(1, n + 1):
            ops.append((f"X{site}", local_operator_on_site("X", site, n)))
            ops.append((f"Y{site}", local_operator_on_site("Y", site, n)))
        for sites in combinations(range(1, n + 1), 2):
            ops.append(pauli_product(n, [(sites[0], "Z"), (sites[1], "Z")]))
        return ops
    if spec.name == "E3_n3":
        ops = build_named_article_error_set(NamedErrorSpec("E2_n3", n, spec.k))
        ops.append(pauli_product(n, [(1, "Z"), (2, "Z"), (3, "Z")]))
        return ops
    if spec.name == "E4_n3":
        for site in range(1, n + 1):
            ops.append((f"X{site}", local_operator_on_site("X", site, n)))
            ops.append((f"Z{site}", local_operator_on_site("Z", site, n)))
        for i, j in combinations(range(1, n + 1), 2):
            ops.append(pauli_product(n, [(i, "X"), (j, "X")]))
            ops.append(pauli_product(n, [(i, "Z"), (j, "Z")]))
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if i == j:
                    continue
                ops.append(pauli_product(n, [(i, "X"), (j, "Z")]))
        return ops
    raise ValueError(f"Unknown named article error spec {spec.name!r}")


def build_op_list(
    error_ops: list[tuple[str, np.ndarray]],
    kl_level: str,
    drop_identity_in_detect: bool = True,
) -> list[tuple[str, np.ndarray]]:
    def canonicalize_hermitian(op: np.ndarray, tol: float = 1e-10) -> np.ndarray:
        hermitian = 0.5 * (op + op.conj().T)
        if np.linalg.norm(op - hermitian) > tol:
            raise ValueError("Expected a Hermitian operator after KL product decomposition.")
        flattened = hermitian.reshape(-1)
        sign = 1.0
        for value in flattened:
            if abs(value.real) > tol:
                sign = 1.0 if value.real > 0 else -1.0
                break
            if abs(value.imag) > tol:
                sign = 1.0 if value.imag > 0 else -1.0
                break
        return np.asarray(sign * hermitian, dtype=DTYPE_NP)

    def append_unique(
        out: list[tuple[str, np.ndarray]],
        label: str,
        op: np.ndarray,
        tol: float = 1e-10,
    ) -> None:
        for _, existing in out:
            if np.allclose(op, existing, atol=tol, rtol=0.0):
                return
        out.append((label, np.asarray(op, dtype=DTYPE_NP)))

    if kl_level == "detect":
        if drop_identity_in_detect:
            return [(label, op) for label, op in error_ops if label != "I"]
        return list(error_ops)
    if kl_level == "correct":
        out: list[tuple[str, np.ndarray]] = []
        for index, (label_a, op_a) in enumerate(error_ops):
            for label_b, op_b in error_ops[index + 1 :]:
                product = op_a.conj().T @ op_b
                hermitian = 0.5 * (product + product.conj().T)
                skew_to_hermitian = (product - product.conj().T) / (2.0j)
                if np.linalg.norm(hermitian) > 1e-10:
                    append_unique(
                        out,
                        f"H[({label_a})^dag({label_b})]",
                        canonicalize_hermitian(hermitian),
                    )
                if np.linalg.norm(skew_to_hermitian) > 1e-10:
                    append_unique(
                        out,
                        f"K[({label_a})^dag({label_b})]",
                        canonicalize_hermitian(skew_to_hermitian),
                    )
        return out
    raise ValueError("kl_level must be 'detect' or 'correct'")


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


def to_torch_matrix(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.asarray(array, dtype=DTYPE_NP), dtype=DTYPE_TORCH)


class BaseSpectrumModel(torch.nn.Module):
    def __init__(
        self,
        op_list: list[np.ndarray],
        code_k: int,
        penalty_kl: float,
        penalty_sym: float,
        validate_generators: list[np.ndarray] | None = None,
        soft_generators: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        if len(op_list) == 0:
            raise ValueError("op_list must be non-empty")
        self.register_buffer("op_list", to_torch_matrix(np.stack(op_list, axis=0)))
        self.code_k = int(code_k)
        self.penalty_kl = float(penalty_kl)
        self.penalty_sym = float(penalty_sym)
        self.lambda_target: torch.Tensor | str | None = None
        self.validate_generators = [] if validate_generators is None else [to_torch_matrix(x) for x in validate_generators]
        self.soft_generators = [] if soft_generators is None else [to_torch_matrix(x) for x in soft_generators]

    def build_code(self) -> torch.Tensor:
        raise NotImplementedError

    def set_lambda_target(self, target: str | float | np.ndarray | None) -> None:
        if target is None:
            self.lambda_target = None
            return
        if isinstance(target, str):
            if target not in {"min", "max"}:
                raise ValueError("String lambda_target must be 'min' or 'max'")
            self.lambda_target = target
            return
        tensor = torch.tensor(target, dtype=REAL_DTYPE_TORCH).reshape(-1)
        self.lambda_target = tensor[0] if tensor.numel() == 1 else tensor

    def _symmetry_residual(self, code: torch.Tensor, generators: list[torch.Tensor]) -> torch.Tensor:
        if not generators:
            return torch.tensor(0.0, dtype=REAL_DTYPE_TORCH)
        projector = code @ code.T.conj()
        total = torch.tensor(0.0, dtype=REAL_DTYPE_TORCH)
        for generator in generators:
            diff = projector - generator @ projector @ generator.T.conj()
            total = total + (diff.abs() ** 2).sum().real
        return total

    def forward(self, return_info: bool = False):  # type: ignore[override]
        code = self.build_code()
        compressed = code.T.conj() @ self.op_list @ code
        diag = torch.diagonal(compressed, dim1=1, dim2=2)
        offdiag = compressed - torch.diag_embed(diag)
        loss_offdiag = (offdiag.abs() ** 2).sum().real

        diag_real = diag.real
        diag_mean = diag_real.mean(dim=1, keepdim=True)
        loss_diag = ((diag_real - diag_mean) ** 2).sum()

        lambdas = diag_mean.squeeze(1)
        lambda2 = torch.dot(lambdas, lambdas)
        if self.lambda_target is None:
            loss_lambda = torch.tensor(0.0, dtype=REAL_DTYPE_TORCH)
        elif isinstance(self.lambda_target, str):
            loss_lambda = lambda2 if self.lambda_target == "min" else -lambda2
        elif self.lambda_target.numel() == 1:
            loss_lambda = (lambda2 - self.lambda_target**2) ** 2
        else:
            loss_lambda = torch.dot(lambdas - self.lambda_target, lambdas - self.lambda_target)

        loss_sym_soft = self._symmetry_residual(code, self.soft_generators)
        loss_sym_validate = self._symmetry_residual(code, self.validate_generators)
        total = self.penalty_kl * (loss_offdiag + loss_diag) + self.penalty_sym * loss_sym_soft + loss_lambda

        if return_info:
            return total, {
                "loss": (total, loss_offdiag, loss_diag, loss_lambda, loss_sym_soft),
                "code": code,
                "lambda2": lambda2,
                "sym_residual": loss_sym_validate,
            }
        return total


class UnconstrainedModel(BaseSpectrumModel):
    def __init__(
        self,
        op_list: list[np.ndarray],
        dim: int,
        code_k: int,
        penalty_kl: float,
        penalty_sym: float,
        validate_generators: list[np.ndarray] | None = None,
        soft_generators: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__(op_list, code_k, penalty_kl, penalty_sym, validate_generators, soft_generators)
        self.fixed_code: torch.Tensor | None = None
        if dim == 1 and code_k == 1:
            self.register_buffer("fixed_code_tensor", torch.eye(1, dtype=DTYPE_TORCH))
            self.fixed_code = self.fixed_code_tensor
            self.manifold = None
        else:
            self.manifold = numqi.manifold.Stiefel(dim, code_k, dtype=DTYPE_TORCH)

    def build_code(self) -> torch.Tensor:
        if self.fixed_code is not None:
            return self.fixed_code
        assert self.manifold is not None
        return self.manifold()


class EmbeddedModel(BaseSpectrumModel):
    def __init__(
        self,
        op_list: list[np.ndarray],
        basis: np.ndarray,
        code_k: int,
        penalty_kl: float,
        penalty_sym: float,
        validate_generators: list[np.ndarray] | None = None,
        soft_generators: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__(op_list, code_k, penalty_kl, penalty_sym, validate_generators, soft_generators)
        if basis.shape[1] < code_k:
            raise ValueError(f"Basis dim {basis.shape[1]} is smaller than K={code_k}")
        self.register_buffer("basis", to_torch_matrix(basis))
        self.fixed_code: torch.Tensor | None = None
        if basis.shape[1] == code_k == 1:
            self.manifold = None
            self.fixed_code = self.basis
        else:
            self.manifold = numqi.manifold.Stiefel(basis.shape[1], code_k, dtype=DTYPE_TORCH)

    def build_code(self) -> torch.Tensor:
        if self.fixed_code is not None:
            return self.fixed_code
        assert self.manifold is not None
        return self.basis @ self.manifold()


class CyclicProjectorModel(BaseSpectrumModel):
    def __init__(
        self,
        op_list: list[np.ndarray],
        sector_bases: tuple[np.ndarray, ...],
        allocation: tuple[int, ...],
        penalty_kl: float,
        penalty_sym: float,
        validate_generators: list[np.ndarray] | None = None,
        soft_generators: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__(op_list, sum(allocation), penalty_kl, penalty_sym, validate_generators, soft_generators)
        self.allocation = allocation
        self.basis_tensors: list[torch.Tensor] = []
        self.fixed_flags: list[bool] = []
        self.blocks = torch.nn.ModuleList()
        for basis, rank in zip(sector_bases, allocation):
            if rank <= 0:
                continue
            self.basis_tensors.append(to_torch_matrix(basis))
            if basis.shape[1] == rank == 1:
                self.fixed_flags.append(True)
                self.blocks.append(torch.nn.Identity())
            else:
                self.fixed_flags.append(False)
                self.blocks.append(numqi.manifold.Stiefel(basis.shape[1], rank, dtype=DTYPE_TORCH))

    def build_code(self) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        for basis, is_fixed, block in zip(self.basis_tensors, self.fixed_flags, self.blocks):
            if is_fixed:
                pieces.append(basis)
            else:
                pieces.append(basis @ block())
        if not pieces:
            raise RuntimeError("No active cyclic projector blocks")
        return torch.cat(pieces, dim=1)


class PIProjectorModel(BaseSpectrumModel):
    def __init__(
        self,
        op_list: list[np.ndarray],
        blocks: tuple[SpinBlock, ...],
        allocation: tuple[int, ...],
        penalty_kl: float,
        penalty_sym: float,
        validate_generators: list[np.ndarray] | None = None,
        soft_generators: list[np.ndarray] | None = None,
    ) -> None:
        code_k = sum(rank * block.multiplicity for rank, block in zip(allocation, blocks))
        super().__init__(op_list, code_k, penalty_kl, penalty_sym, validate_generators, soft_generators)
        self.block_bases: list[torch.Tensor] = []
        self.block_multiplicities: list[int] = []
        self.fixed_flags: list[bool] = []
        self.blocks = torch.nn.ModuleList()
        self.allocation = allocation
        for block, rank in zip(blocks, allocation):
            if rank <= 0:
                continue
            self.block_bases.append(to_torch_matrix(block.basis))
            self.block_multiplicities.append(block.multiplicity)
            if block.spin_dim == rank == 1:
                self.fixed_flags.append(True)
                self.blocks.append(torch.nn.Identity())
            else:
                self.fixed_flags.append(False)
                self.blocks.append(numqi.manifold.Stiefel(block.spin_dim, rank, dtype=DTYPE_TORCH))

    def build_code(self) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        for basis, multiplicity, is_fixed, block in zip(
            self.block_bases, self.block_multiplicities, self.fixed_flags, self.blocks
        ):
            if is_fixed:
                v_j = torch.ones((1, 1), dtype=DTYPE_TORCH)
            else:
                v_j = block()
            # The spin-block basis is stored in multiplicity-major order,
            # implementing M_j ⊗ R_j. Projector-level permutation invariance
            # therefore requires I_{M_j} ⊗ P_j.
            kron_piece = torch.kron(torch.eye(multiplicity, dtype=DTYPE_TORCH), v_j)
            pieces.append(basis @ kron_piece)
        if not pieces:
            raise RuntimeError("No active PI projector blocks")
        return torch.cat(pieces, dim=1)


def evaluate_candidate(model: BaseSpectrumModel) -> Candidate:
    with torch.no_grad():
        _, info = model(return_info=True)
        total, offdiag, diag, lambda_loss, symmetry_loss = info["loss"]
        lambda2 = float(info["lambda2"])
        residual = float(offdiag + diag)
        sym_residual = float(info["sym_residual"])
        return Candidate(
            total_loss=float(total),
            kl_offdiag=float(offdiag),
            kl_diag=float(diag),
            lambda_loss=float(lambda_loss),
            symmetry_loss=float(symmetry_loss),
            lambda2=lambda2,
            residual=residual,
            sym_residual=sym_residual,
        )


def candidate_is_feasible(candidate: Candidate, config: SearchConfig) -> bool:
    return candidate.residual < config.constraint_threshold and candidate.sym_residual < config.sym_threshold


def optimize_target(
    model: BaseSpectrumModel,
    target: str | float,
    config: SearchConfig,
    seed: int,
) -> tuple[Candidate | None, Candidate]:
    model.set_lambda_target(target)
    if sum(parameter.numel() for parameter in model.parameters()) == 0:
        candidate = evaluate_candidate(model)
        feasible = candidate if candidate_is_feasible(candidate, config) else None
        return feasible, candidate

    callback = numqi.optimize.MinimizeCallback(print_freq=config.print_freq)
    numqi.optimize.minimize(
        model,
        theta0="uniform",
        num_repeat=config.num_repeat,
        tol=config.tol,
        print_freq=config.print_freq,
        maxiter=config.maxiter,
        early_stop_threshold=config.early_stop_threshold,
        callback=callback,
        seed=seed,
    )

    feasible_candidates: list[Candidate] = []
    fallback_candidates: list[Candidate] = []
    with torch.no_grad():
        for state in callback.history_state:
            numqi.optimize.set_model_flat_parameter(model, state["optim_x"])
            candidate = evaluate_candidate(model)
            fallback_candidates.append(candidate)
            if candidate_is_feasible(candidate, config):
                feasible_candidates.append(candidate)
        final_candidate = evaluate_candidate(model)
        fallback_candidates.append(final_candidate)
        if candidate_is_feasible(final_candidate, config):
            feasible_candidates.append(final_candidate)

    fallback_best = min(
        fallback_candidates,
        key=lambda item: (item.residual + item.sym_residual, abs(item.lambda_loss), item.total_loss),
    )
    if not feasible_candidates:
        return None, fallback_best
    if target == "min":
        best = min(feasible_candidates, key=lambda item: (item.lambda2, item.total_loss))
    elif target == "max":
        best = max(feasible_candidates, key=lambda item: (item.lambda2, -item.total_loss))
    else:
        target_lambda2 = float(target) ** 2
        best = min(feasible_candidates, key=lambda item: (abs(item.lambda2 - target_lambda2), item.total_loss))
    return best, fallback_best


def optimize_target_legacy_scan(
    model: BaseSpectrumModel,
    target: float,
    config: SearchConfig,
    seed: int,
) -> Candidate | None:
    model.set_lambda_target(target)
    if sum(parameter.numel() for parameter in model.parameters()) == 0:
        candidate = evaluate_candidate(model)
        return candidate if candidate_is_feasible(candidate, config) else None

    callback = numqi.optimize.MinimizeCallback(print_freq=config.print_freq)
    numqi.optimize.minimize(
        model,
        theta0="uniform",
        num_repeat=config.num_repeat,
        tol=config.tol,
        print_freq=config.print_freq,
        maxiter=config.maxiter,
        early_stop_threshold=config.early_stop_threshold,
        callback=callback,
        seed=seed,
    )

    feasible_candidates: list[Candidate] = []
    with torch.no_grad():
        for state in callback.history_state:
            numqi.optimize.set_model_flat_parameter(model, state["optim_x"])
            candidate = evaluate_candidate(model)
            if candidate_is_feasible(candidate, config):
                feasible_candidates.append(candidate)
    if not feasible_candidates:
        return None
    return min(feasible_candidates, key=lambda item: item.lambda_loss)


def build_mode_backend_plan(
    row: TableRow | NamedErrorSpec,
    mode: str,
    op_list: list[np.ndarray],
    config: SearchConfig,
    use_soft_symmetry: bool = False,
    soft_only: bool = False,
    kl_level: str = "detect",
) -> ModeBackendPlan:
    n = row.n
    k = row.k
    dim = 2**n
    branches: list[BranchSpec] = []

    legacy_detect_scan = (
        config.legacy_detect_backend
        and kl_level == "detect"
        and mode in {MODE_UNCONSTRAINED, MODE_CYCLIC_BASIS}
        and config.scan_count > 0
        and not use_soft_symmetry
        and not soft_only
    )

    cyclic_shift, cyclic_bases = cyclic_sector_bases(n)
    pi_generators = adjacent_swap_generators(n)
    cyclic_generators = [cyclic_shift]

    if mode == MODE_UNCONSTRAINED:
        branches.append(BranchSpec("full", UnconstrainedModel(op_list, dim, k, config.penalty_kl, 0.0, None, None)))
        return ModeBackendPlan(branches=branches, target_optimizer="legacy_scan" if legacy_detect_scan else "general", use_endpoint_pass=not legacy_detect_scan)

    if mode == MODE_CYCLIC_BASIS:
        basis = legacy_cyclic_k0_embedding(n) if legacy_detect_scan else cyclic_bases[0]
        if basis.shape[1] < k:
            return ModeBackendPlan(branches=[], target_optimizer="general", use_endpoint_pass=True)
        branches.append(
            BranchSpec(
                "k0",
                EmbeddedModel(
                    op_list,
                    basis,
                    k,
                    config.penalty_kl,
                    config.penalty_sym if (use_soft_symmetry and not legacy_detect_scan) else 0.0,
                    None if legacy_detect_scan else cyclic_generators,
                    None if legacy_detect_scan or not use_soft_symmetry else cyclic_generators,
                ),
            )
        )
        return ModeBackendPlan(branches=branches, target_optimizer="legacy_scan" if legacy_detect_scan else "general", use_endpoint_pass=not legacy_detect_scan)

    if mode == MODE_CYCLIC_PROJECTOR:
        if soft_only:
            branches.append(
                BranchSpec(
                    "soft",
                    UnconstrainedModel(
                        op_list,
                        dim,
                        k,
                        config.penalty_kl,
                        config.penalty_sym,
                        cyclic_generators,
                        cyclic_generators,
                    ),
                )
            )
            return ModeBackendPlan(branches=branches, target_optimizer="general", use_endpoint_pass=True)
        capacities = [basis.shape[1] for basis in cyclic_bases]
        allocations = enumerate_rank_allocations(k, capacities)
        for allocation in allocations:
            if sum(1 for value in allocation if value > 0) == 0:
                continue
            descriptor = "[" + ",".join(str(value) for value in allocation) + "]"
            branches.append(
                BranchSpec(
                    descriptor,
                    CyclicProjectorModel(
                        op_list,
                        cyclic_bases,
                        allocation,
                        config.penalty_kl,
                        config.penalty_sym if use_soft_symmetry else 0.0,
                        cyclic_generators,
                        cyclic_generators if use_soft_symmetry else None,
                    ),
                )
            )
        return ModeBackendPlan(branches=branches, target_optimizer="general", use_endpoint_pass=True)

    if mode == MODE_PI_BASIS:
        basis = fully_symmetric_basis(n)
        if basis.shape[1] < k:
            return ModeBackendPlan(branches=[], target_optimizer="general", use_endpoint_pass=True)
        branches.append(
            BranchSpec(
                "sym",
                EmbeddedModel(
                    op_list,
                    basis,
                    k,
                    config.penalty_kl,
                    config.penalty_sym if use_soft_symmetry else 0.0,
                    pi_generators,
                    pi_generators if use_soft_symmetry else None,
                ),
            )
        )
        return ModeBackendPlan(branches=branches, target_optimizer="general", use_endpoint_pass=True)

    if mode == MODE_PI_PROJECTOR:
        if soft_only:
            branches.append(
                BranchSpec(
                    "soft",
                    UnconstrainedModel(
                        op_list,
                        dim,
                        k,
                        config.penalty_kl,
                        config.penalty_sym,
                        pi_generators,
                        pi_generators,
                    ),
                )
            )
            return ModeBackendPlan(branches=branches, target_optimizer="general", use_endpoint_pass=True)
        blocks = spin_blocks(n)
        allocations = enumerate_pi_allocations(k, blocks)
        for allocation in allocations:
            descriptor = "[" + ",".join(str(value) for value in allocation) + "]"
            branches.append(
                BranchSpec(
                    descriptor,
                    PIProjectorModel(
                        op_list,
                        blocks,
                        allocation,
                        config.penalty_kl,
                        config.penalty_sym if use_soft_symmetry else 0.0,
                        pi_generators,
                        pi_generators if use_soft_symmetry else None,
                    ),
                )
            )
        return ModeBackendPlan(branches=branches, target_optimizer="general", use_endpoint_pass=True)

    raise ValueError(f"Unknown mode {mode!r}")


def run_mode_interval(
    row: TableRow | NamedErrorSpec,
    mode: str,
    op_list: list[np.ndarray],
    config: SearchConfig,
    use_soft_symmetry: bool = False,
    soft_only: bool = False,
    kl_level: str = "detect",
) -> IntervalResult:
    plan = build_mode_backend_plan(
        row=row,
        mode=mode,
        op_list=op_list,
        config=config,
        use_soft_symmetry=use_soft_symmetry,
        soft_only=soft_only,
        kl_level=kl_level,
    )
    if not plan.branches:
        return IntervalResult(mode, False, None, None, [], 0, None, None)

    best_min: ModeCandidate | None = None
    best_max: ModeCandidate | None = None
    validated_values: set[float] = set()
    row_tag = row.name if isinstance(row, NamedErrorSpec) else row.tag

    if plan.use_endpoint_pass:
        for branch in plan.branches:
            seed_min = hash_seed(mode, branch.allocation, "min", row.n, row.k, row_tag, base=config.seed)
            seed_max = hash_seed(mode, branch.allocation, "max", row.n, row.k, row_tag, base=config.seed)
            candidate_min, _ = optimize_target(branch.model, "min", config, seed_min)
            candidate_max, _ = optimize_target(branch.model, "max", config, seed_max)
            if candidate_min is not None:
                validated_values.add(math.sqrt(max(candidate_min.lambda2, 0.0)))
                if best_min is None or candidate_min.lambda2 < best_min.candidate.lambda2:
                    best_min = ModeCandidate(branch.allocation, candidate_min)
                if best_max is None or candidate_min.lambda2 > best_max.candidate.lambda2:
                    best_max = ModeCandidate(branch.allocation, candidate_min)
            if candidate_max is not None:
                validated_values.add(math.sqrt(max(candidate_max.lambda2, 0.0)))
                if best_min is None or candidate_max.lambda2 < best_min.candidate.lambda2:
                    best_min = ModeCandidate(branch.allocation, candidate_max)
                if best_max is None or candidate_max.lambda2 > best_max.candidate.lambda2:
                    best_max = ModeCandidate(branch.allocation, candidate_max)

    if config.scan_count > 0:
        targets_lambda2 = np.linspace(config.scan_lambda2_min, config.scan_lambda2_max, config.scan_count)
        for target_lambda2 in targets_lambda2:
            target = math.sqrt(max(float(target_lambda2), 0.0))
            for branch in plan.branches:
                seed_target = hash_seed(
                    mode,
                    branch.allocation,
                    f"scan:{target_lambda2:.8f}",
                    row.n,
                    row.k,
                    row_tag,
                    base=config.seed,
                )
                if plan.target_optimizer == "legacy_scan":
                    candidate_target = optimize_target_legacy_scan(branch.model, float(target), config, seed_target)
                else:
                    candidate_target, _ = optimize_target(branch.model, float(target), config, seed_target)
                if candidate_target is not None:
                    achieved = math.sqrt(max(candidate_target.lambda2, 0.0))
                    validated_values.add(achieved)
                    if best_min is None or candidate_target.lambda2 < best_min.candidate.lambda2:
                        best_min = ModeCandidate(branch.allocation, candidate_target)
                    if best_max is None or candidate_target.lambda2 > best_max.candidate.lambda2:
                        best_max = ModeCandidate(branch.allocation, candidate_target)
                    break

    if not validated_values:
        return IntervalResult(
            mode,
            False,
            None,
            None,
            [],
            len(plan.branches),
            None if best_min is None else best_min.allocation,
            None if best_max is None else best_max.allocation,
        )

    return IntervalResult(
        mode,
        True,
        min(validated_values),
        max(validated_values),
        sorted(validated_values),
        len(plan.branches),
        None if best_min is None else best_min.allocation,
        None if best_max is None else best_max.allocation,
    )


def symbolic_number(value: float, tol: float = 5e-4) -> str:
    known = [
        (0.0, "0"),
        (1.0, "1"),
        (math.sqrt(0.2), r"\sqrt{0.2}"),
        (math.sqrt(1.25), r"\sqrt{1.25}"),
        (math.sqrt(2.5), r"\sqrt{2.5}"),
        (math.sqrt(3.0), r"\sqrt{3}"),
        (1.0 / math.sqrt(3.0), r"1/\sqrt{3}"),
    ]
    for target, label in known:
        if abs(value - target) < tol:
            return label
    return rf"\approx {value:.4f}"


def latex_interval(result: IntervalResult) -> str:
    if not result.feasible:
        return r"\emptyset"
    assert result.lambda_min is not None and result.lambda_max is not None
    if abs(result.lambda_max - result.lambda_min) < 5e-4:
        return r"\{" + symbolic_number(result.lambda_min) + r"\}"
    return "[" + symbolic_number(result.lambda_min) + ", " + symbolic_number(result.lambda_max) + "]"


def partial_numeric_string(result: IntervalResult | None) -> str:
    return "pending" if result is None else result.as_numeric_string()


def partial_latex_interval(result: IntervalResult | None) -> str:
    return r"\text{pending}" if result is None else latex_interval(result)


def build_table_error_ops(row: TableRow, kl_level: str) -> list[tuple[str, np.ndarray]]:
    return build_op_list(build_table_error_set(row), kl_level=kl_level)


def build_named_error_ops(spec: NamedErrorSpec, kl_level: str) -> list[tuple[str, np.ndarray]]:
    return build_op_list(build_named_article_error_set(spec), kl_level=kl_level)


def ascii_table_line(columns: list[str], widths: list[int]) -> str:
    return " | ".join(text.ljust(width) for text, width in zip(columns, widths))


def print_paper_table(results: list[tuple[TableRow, dict[str, IntervalResult]]]) -> None:
    headers = ["r", "n", "K", "d", "Unconstrained", "Cyclic basis", "Cyclic projector", "PI basis", "PI projector"]
    rows: list[list[str]] = []
    for row, result_map in results:
        rows.append(
            [
                "-" if row.r is None else str(row.r),
                str(row.n),
                str(row.k),
                row.d,
                result_map[MODE_UNCONSTRAINED].as_numeric_string(),
                result_map[MODE_CYCLIC_BASIS].as_numeric_string(),
                result_map[MODE_CYCLIC_PROJECTOR].as_numeric_string(),
                result_map[MODE_PI_BASIS].as_numeric_string(),
                result_map[MODE_PI_PROJECTOR].as_numeric_string(),
            ]
        )
    widths = [max(len(header), *(len(row[index]) for row in rows)) for index, header in enumerate(headers)]
    print(ascii_table_line(headers, widths))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(ascii_table_line(row, widths))


def write_live_table_csv(path: Path, results: list[tuple[TableRow, dict[str, IntervalResult | None]]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "r",
                "n",
                "K",
                "d",
                "unconstrained",
                "cyclic_basis",
                "cyclic_projector",
                "pi_basis",
                "pi_projector",
            ]
        )
        for row, result_map in results:
            writer.writerow(
                [
                    "-" if row.r is None else row.r,
                    row.n,
                    row.k,
                    row.d,
                    partial_numeric_string(result_map.get(MODE_UNCONSTRAINED)),
                    partial_numeric_string(result_map.get(MODE_CYCLIC_BASIS)),
                    partial_numeric_string(result_map.get(MODE_CYCLIC_PROJECTOR)),
                    partial_numeric_string(result_map.get(MODE_PI_BASIS)),
                    partial_numeric_string(result_map.get(MODE_PI_PROJECTOR)),
                ]
            )


def write_live_table_markdown(path: Path, results: list[tuple[TableRow, dict[str, IntervalResult | None]]]) -> None:
    lines = [
        "| r | n | K | d | Unconstrained | Cyclic basis | Cyclic projector | PI basis | PI projector |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row, result_map in results:
        lines.append(
            f"| {'-' if row.r is None else row.r} | {row.n} | {row.k} | {row.d} | "
            f"{partial_numeric_string(result_map.get(MODE_UNCONSTRAINED))} | "
            f"{partial_numeric_string(result_map.get(MODE_CYCLIC_BASIS))} | "
            f"{partial_numeric_string(result_map.get(MODE_CYCLIC_PROJECTOR))} | "
            f"{partial_numeric_string(result_map.get(MODE_PI_BASIS))} | "
            f"{partial_numeric_string(result_map.get(MODE_PI_PROJECTOR))} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_live_table_comparison(path: Path, results: list[tuple[TableRow, dict[str, IntervalResult | None]]]) -> None:
    lines: list[str] = []
    for row, result_map in results:
        lines.append(f"[{row.tag}]")
        expected = PAPER_TABLE_EXPECTED.get(row.row_key, {})
        for mode in ALL_MODES:
            result = result_map.get(mode)
            computed = partial_latex_interval(result)
            paper = expected.get(mode, "<none>")
            status = "pending" if result is None else ("MATCH" if computed == paper else "DIFF")
            lines.append(f"{mode:18s} status={status:7s} computed={computed:24s} paper={paper}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_paper_table_csv(path: Path, results: list[tuple[TableRow, dict[str, IntervalResult]]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "r",
                "n",
                "K",
                "d",
                "unconstrained_min",
                "unconstrained_max",
                "cyclic_basis_min",
                "cyclic_basis_max",
                "cyclic_projector_min",
                "cyclic_projector_max",
                "pi_basis_min",
                "pi_basis_max",
                "pi_projector_min",
                "pi_projector_max",
            ]
        )
        for row, result_map in results:
            writer.writerow(
                [
                    "-" if row.r is None else row.r,
                    row.n,
                    row.k,
                    row.d,
                    result_map[MODE_UNCONSTRAINED].lambda_min,
                    result_map[MODE_UNCONSTRAINED].lambda_max,
                    result_map[MODE_CYCLIC_BASIS].lambda_min,
                    result_map[MODE_CYCLIC_BASIS].lambda_max,
                    result_map[MODE_CYCLIC_PROJECTOR].lambda_min,
                    result_map[MODE_CYCLIC_PROJECTOR].lambda_max,
                    result_map[MODE_PI_BASIS].lambda_min,
                    result_map[MODE_PI_BASIS].lambda_max,
                    result_map[MODE_PI_PROJECTOR].lambda_min,
                    result_map[MODE_PI_PROJECTOR].lambda_max,
                ]
            )


def write_paper_table_latex(path: Path, results: list[tuple[TableRow, dict[str, IntervalResult]]]) -> None:
    lines = [
        r"\begin{tabular}{|c|c|c|c|c|c|c|c|c|}",
        r"\hline",
        r"\textbf{r} & \textbf{n} & \textbf{K} & \textbf{d} & \textbf{Unconstrained} & \textbf{Cyclic basis} & \textbf{Cyclic projector} & \textbf{PI basis} & \textbf{PI projector} \\",
        r"\hline",
    ]
    for row, result_map in results:
        line = (
            f"{'-' if row.r is None else row.r} & {row.n} & {row.k} & {row.d} & "
            f"${latex_interval(result_map[MODE_UNCONSTRAINED])}$ & "
            f"${latex_interval(result_map[MODE_CYCLIC_BASIS])}$ & "
            f"${latex_interval(result_map[MODE_CYCLIC_PROJECTOR])}$ & "
            f"${latex_interval(result_map[MODE_PI_BASIS])}$ & "
            f"${latex_interval(result_map[MODE_PI_PROJECTOR])}$ \\\\"
        )
        lines.append(line)
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_paper_table_comparison(path: Path, results: list[tuple[TableRow, dict[str, IntervalResult]]]) -> None:
    lines: list[str] = []
    for row, result_map in results:
        lines.append(f"[{row.tag}]")
        expected = PAPER_TABLE_EXPECTED.get(row.row_key, {})
        for mode in ALL_MODES:
            computed = latex_interval(result_map[mode])
            paper = expected.get(mode, "<none>")
            lines.append(f"{mode:18s} computed={computed:24s} paper={paper}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def paper_table_action(args: argparse.Namespace) -> None:
    config = SearchConfig(
        penalty_kl=args.penalty_kl,
        penalty_sym=args.penalty_sym,
        constraint_threshold=args.constraint_threshold,
        sym_threshold=args.sym_threshold,
        num_repeat=args.num_repeat,
        tol=args.tol,
        maxiter=args.maxiter,
        early_stop_threshold=args.early_stop_threshold,
        print_freq=args.print_freq,
        scan_count=args.scan_count,
        scan_lambda2_min=args.scan_lambda2_min,
        scan_lambda2_max=args.scan_lambda2_max,
        legacy_detect_backend=args.legacy_detect_backend,
        seed=args.seed,
    )
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    live_csv_path = outdir / "jhrv_paper_table_live.csv"
    live_md_path = outdir / "jhrv_paper_table_live.md"
    live_compare_path = outdir / "jhrv_paper_table_live_vs_tex.txt"

    results: list[tuple[TableRow, dict[str, IntervalResult]]] = []
    live_results: list[tuple[TableRow, dict[str, IntervalResult | None]]] = [
        (row, {mode: None for mode in ALL_MODES}) for row in PAPER_TABLE_ROWS
    ]
    write_live_table_csv(live_csv_path, live_results)
    write_live_table_markdown(live_md_path, live_results)
    write_live_table_comparison(live_compare_path, live_results)
    for row in PAPER_TABLE_ROWS:
        print(f"[row] {row.tag}")
        matrices = [op for _, op in build_table_error_ops(row, kl_level=args.kl_level)]
        mode_results: dict[str, IntervalResult] = {}
        live_row_map = next(result_map for live_row, result_map in live_results if live_row == row)
        for mode in ALL_MODES:
            print(f"  [mode] {mode}")
            interval = run_mode_interval(
                row,
                mode,
                matrices,
                config,
                use_soft_symmetry=args.use_soft_symmetry,
                soft_only=args.soft_only,
                kl_level=args.kl_level,
            )
            mode_results[mode] = interval
            live_row_map[mode] = interval
            write_live_table_csv(live_csv_path, live_results)
            write_live_table_markdown(live_md_path, live_results)
            write_live_table_comparison(live_compare_path, live_results)
            print(f"    -> {interval.as_numeric_string()}")
        results.append((row, mode_results))

    print()
    print_paper_table(results)
    csv_path = outdir / "jhrv_paper_table.csv"
    latex_path = outdir / "jhrv_paper_table.tex"
    compare_path = outdir / "jhrv_paper_table_vs_tex.txt"
    write_paper_table_csv(csv_path, results)
    write_paper_table_latex(latex_path, results)
    write_paper_table_comparison(compare_path, results)
    print()
    print(f"[save] csv   -> {csv_path}")
    print(f"[save] latex -> {latex_path}")
    print(f"[save] cmp   -> {compare_path}")
    print(f"[save] live csv -> {live_csv_path}")
    print(f"[save] live md  -> {live_md_path}")
    print(f"[save] live cmp -> {live_compare_path}")


def named_case_action(args: argparse.Namespace) -> None:
    config = SearchConfig(
        penalty_kl=args.penalty_kl,
        penalty_sym=args.penalty_sym,
        constraint_threshold=args.constraint_threshold,
        sym_threshold=args.sym_threshold,
        num_repeat=args.num_repeat,
        tol=args.tol,
        maxiter=args.maxiter,
        early_stop_threshold=args.early_stop_threshold,
        print_freq=args.print_freq,
        scan_count=args.scan_count,
        scan_lambda2_min=args.scan_lambda2_min,
        scan_lambda2_max=args.scan_lambda2_max,
        legacy_detect_backend=args.legacy_detect_backend,
        seed=args.seed,
    )
    spec = next(item for item in NAMED_ARTICLE_ERRORS if item.name == args.name)
    matrices = [op for _, op in build_named_error_ops(spec, kl_level=args.kl_level)]
    print(f"[named] {spec.name} n={spec.n} K={spec.k} |ops|={len(matrices)}")
    for mode in ALL_MODES:
        result = run_mode_interval(
            spec,
            mode,
            matrices,
            config,
            use_soft_symmetry=args.use_soft_symmetry,
            soft_only=args.soft_only,
            kl_level=args.kl_level,
        )
        print(f"{mode:18s} -> {latex_interval(result)} ({result.as_numeric_string()})")


def single_row_action(args: argparse.Namespace) -> None:
    row = TableRow(
        r=None if args.r in {None, "-", "none", "None"} else int(args.r),
        n=int(args.n),
        k=int(args.k),
        d=str(args.d),
    )
    config = SearchConfig(
        penalty_kl=args.penalty_kl,
        penalty_sym=args.penalty_sym,
        constraint_threshold=args.constraint_threshold,
        sym_threshold=args.sym_threshold,
        num_repeat=args.num_repeat,
        tol=args.tol,
        maxiter=args.maxiter,
        early_stop_threshold=args.early_stop_threshold,
        print_freq=args.print_freq,
        scan_count=args.scan_count,
        scan_lambda2_min=args.scan_lambda2_min,
        scan_lambda2_max=args.scan_lambda2_max,
        legacy_detect_backend=args.legacy_detect_backend,
        seed=args.seed,
    )
    matrices = [op for _, op in build_table_error_ops(row, kl_level=args.kl_level)]
    print(f"[row] {row.tag} |ops|={len(matrices)}")
    modes = ALL_MODES if args.mode == "all" else (args.mode,)
    for mode in modes:
        result = run_mode_interval(
            row,
            mode,
            matrices,
            config,
            use_soft_symmetry=args.use_soft_symmetry,
            soft_only=args.soft_only,
            kl_level=args.kl_level,
        )
        print(f"{mode:18s} -> {latex_interval(result)} ({result.as_numeric_string()})")


def diagnostics_action(args: argparse.Namespace) -> None:
    n = int(args.n)
    shift, cyclic_bases = cyclic_sector_bases(n)
    blocks = spin_blocks(n)
    print(f"[diag] n={n}")
    print(f"[diag] cyclic sector dims: {[basis.shape[1] for basis in cyclic_bases]}")
    print(f"[diag] cyclic total dim : {sum(basis.shape[1] for basis in cyclic_bases)} / {2**n}")
    print(f"[diag] shift unitary err : {np.linalg.norm(shift.conj().T @ shift - np.eye(2**n)):.3e}")
    print("[diag] spin blocks:")
    total = 0
    for block in blocks:
        dim = block.spin_dim * block.multiplicity
        total += dim
        print(f"  j={block.j:<4g} spin_dim={block.spin_dim} multiplicity={block.multiplicity} block_dim={dim}")
    print(f"[diag] spin total dim    : {total} / {2**n}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Full JHRV symmetry scanner using numqi.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--kl-level", default="detect", choices=["detect", "correct"])
    common.add_argument("--penalty-kl", type=float, default=10.0)
    common.add_argument("--penalty-sym", type=float, default=1.0)
    common.add_argument("--constraint-threshold", type=float, default=1e-12)
    common.add_argument("--sym-threshold", type=float, default=1e-12)
    common.add_argument("--num-repeat", type=int, default=16)
    common.add_argument("--tol", type=float, default=1e-15)
    common.add_argument("--maxiter", type=int, default=None)
    common.add_argument("--early-stop-threshold", type=float, default=1e-14)
    common.add_argument("--print-freq", type=int, default=0)
    common.add_argument("--scan-count", type=int, default=0)
    common.add_argument("--scan-lambda2-min", type=float, default=0.0)
    common.add_argument("--scan-lambda2-max", type=float, default=5.0)
    common.add_argument("--legacy-detect-backend", dest="legacy_detect_backend", action="store_true")
    common.add_argument("--no-legacy-detect-backend", dest="legacy_detect_backend", action="store_false")
    common.set_defaults(legacy_detect_backend=True)
    common.add_argument("--seed", type=int, default=7)
    common.add_argument("--use-soft-symmetry", action="store_true")
    common.add_argument("--soft-only", action="store_true")

    paper_table = subparsers.add_parser("paper-table", parents=[common], help="Reproduce the 5-column paper table.")
    paper_table.add_argument("--outdir", default="out_jhrv_table")

    named_case = subparsers.add_parser("named-case", parents=[common], help="Run one named article error family.")
    named_case.add_argument("--name", required=True, choices=[item.name for item in NAMED_ARTICLE_ERRORS])

    row_case = subparsers.add_parser("row", parents=[common], help="Run one table-style row.")
    row_case.add_argument("--n", required=True, type=int)
    row_case.add_argument("--k", required=True, type=int)
    row_case.add_argument("--d", required=True, choices=["2", "asym"])
    row_case.add_argument("--r", default="-")
    row_case.add_argument("--mode", default="all", choices=["all", *ALL_MODES])

    diagnostics = subparsers.add_parser("diagnostics", help="Inspect cyclic and spin decompositions.")
    diagnostics.add_argument("--n", type=int, default=5)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    print(f"[setup] torch_threads={torch.get_num_threads()}")
    print(f"[setup] numqi={numqi.__file__}")

    if args.command == "paper-table":
        paper_table_action(args)
        return
    if args.command == "named-case":
        named_case_action(args)
        return
    if args.command == "row":
        single_row_action(args)
        return
    if args.command == "diagnostics":
        diagnostics_action(args)
        return
    raise RuntimeError(f"Unhandled command {args.command!r}")


if __name__ == "__main__":
    main()
