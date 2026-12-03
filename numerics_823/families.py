"""Analytic rank-two distance-three frames on eight qubits, as (256, 2) arrays.

All targets and all intervals below are in squared units s = A1 + A2.
Binary basis indices use little-endian bit numbering (bit zero is site zero).
"""

from itertools import combinations
from math import pi, sqrt

import numpy as np


DICKE_MAX = 68 / 7
DICKE_DROP = 128 / 49
DICKE_MIN = 348 / 49


def _require_interval(value, lo, hi, name):
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")


def _cyclic_seven(s):
    """Seven-qubit cyclic code with A1=0, A2=s (Du et al., arXiv:2410.07983)."""
    _require_interval(s, 0, 7, "s")
    # The cyclic shifts of this bit word form the seven nonzero simplex words.
    fano_word = 0b0010111
    fano_orbit = {
        ((fano_word << shift) | (fano_word >> (7 - shift))) & 127
        for shift in range(7)
    }
    root = sqrt(7 * s)
    c0 = sqrt(root + 8) / 8
    c1 = sqrt(root) / 8
    c3 = (2 / 5) * (sqrt(7) * c0 - sqrt((7 - root) / 8))
    c2 = sqrt(7) * c0 - 2 * c3
    c4 = -sqrt(3) * c1

    zero = np.zeros(128)
    zero[0] = c0
    for index in range(128):
        weight = index.bit_count()
        if weight == 2:
            zero[index] = c1 / sqrt(21)
        elif weight == 4:
            zero[index] = c2 / sqrt(7) if index in fano_orbit else c3 / sqrt(28)
        elif weight == 6:
            zero[index] = c4 / sqrt(7)
    # Spin flip is complement on this real even-weight seed, up to global phase.
    return np.column_stack((zero, zero[::-1]))


def flagged_steane(s):
    """Eight-qubit extension with a single signature coordinate, sqrt(s), 0<=s<=1."""
    _require_interval(s, 0, 1, "s")
    core = _cyclic_seven(0)
    indices = np.arange(128)
    # U = X_0 Z_1 has a syndrome distinct from every weight-zero/one syndrome.
    phase = 1 - 2 * ((indices >> 1) & 1)
    translated = phase[:, None] * core[indices ^ 1]
    even_probability = (1 + sqrt(s)) / 2
    frame = np.empty((256, 2), dtype=np.complex128)
    frame[0::2] = sqrt(even_probability) * core
    frame[1::2] = sqrt(1 - even_probability) * translated
    return frame


def appended_cyclic(s):
    """Seven-qubit cyclic code tensored with |0>; the eight-qubit range is [1,8]."""
    _require_interval(s, 1, 8, "s")
    frame = np.zeros((256, 2), dtype=np.complex128)
    frame[0::2] = _cyclic_seven(s - 1)
    return frame


def phase_dicke(theta):
    """Dicke code with phases on pairs within one block, with 0<=theta<=pi.

    The underlying PI code is Construction 5.1 of Aydin, Alekseyev and Barg
    with (g,m,delta,epsilon)=(2,1,3,-1). The conjugate phase in the first
    logical word cancels all off-diagonal logical compressions. Of the 28
    physical pairs, 16 join different four-qubit blocks. For each such pair
    the transverse correlation norm squared falls by (8/49) sin^2(theta/2).
    Hence s = 68/7 - (128/49) sin^2(theta/2).
    """
    _require_interval(theta, 0, pi, "theta")
    pair_state = np.zeros(256, dtype=np.complex128)
    phase = np.exp(1j * theta)
    for i, j in combinations(range(8), 2):
        pair_state[(1 << i) | (1 << j)] = (phase if j < 4 else 1) / sqrt(28)

    frame = np.empty((256, 2), dtype=np.complex128)
    frame[:, 0] = sqrt(2 / 3) * pair_state[::-1].conj()
    frame[:, 1] = sqrt(2 / 3) * pair_state
    frame[0, 0] = 1 / sqrt(3)
    frame[-1, 1] = -1 / sqrt(3)
    return frame


def exact_frame(s):
    """Return an exact analytic code frame at a prescribed s in [0,68/7].

    The scalar intervals overlap. The representative frames can switch
    branches at s=8, so the selection itself need not be continuous there.
    """
    _require_interval(s, 0, DICKE_MAX, "s")
    if s <= 1:
        return flagged_steane(s)
    if s <= 8:
        return appended_cyclic(s)
    theta = 2 * np.arcsin(sqrt((DICKE_MAX - s) / DICKE_DROP))
    return phase_dicke(theta)
