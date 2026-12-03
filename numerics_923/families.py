"""Explicit rank-two nine-qubit distance-three families, in squared signature units.

The four families give overlapping scalar intervals. The choice at a prescribed
score can switch between families and need not be one continuous path of frames.
"""

from math import acos, comb, cos, pi, sqrt

import numpy as np
from scipy.optimize import brentq


GNU_SCORE = 99 / 8
UPPER_SCORE = 987 / 8 - 33 * sqrt(11)
END_X_SQUARED = (37 - 8 * sqrt(11)) / 5
END_Y = (169 + 60 * sqrt(11)) / 581
END_COSINE = (
    16 * END_X_SQUARED / END_Y
    + (25 * END_X_SQUARED**2 + 14 * END_X_SQUARED - 343) * END_Y
    + 20 * END_X_SQUARED - 28
) / (40 * END_X_SQUARED**1.5)
END_ANGLE = acos(END_COSINE) / 2
_EVEN_MULTIPLICITY = np.array([comb(9, w) for w in range(0, 10, 2)])


def two_flags(polarization):
    """Flag four Steane syndrome sectors. The score is 2t²+t⁴ for t in [0,1]."""
    if not 0 <= polarization <= 1:
        raise ValueError("Flag polarization must lie in [0,1].")
    core = np.zeros((128, 2))
    for word in range(8):
        label = sum(((word & j).bit_count() % 2) << (j - 1) for j in range(1, 8))
        core[label, 0] = core[127 ^ label, 1] = 1 / sqrt(8)
    # A one-site error has syndrome (j,0), (0,j), or (j,j).
    # Differences of these four sectors have syndrome (p,Lp) with
    # p,Lp nonzero and distinct, since L is linear with no fixed point.
    linear_map = [0, 2, 3, 1]
    frame = np.zeros((512, 2))
    zero_probability = (1 + polarization) / 2
    for p in range(4):
        xmask = 1 << (p - 1) if p else 0
        zmask = 1 << (linear_map[p] - 1) if p else 0
        ones = p.bit_count()
        amplitude = sqrt(zero_probability**(2 - ones) * (1 - zero_probability)**ones)
        for i in range(128):
            sign = (-1)**((zmask & i).bit_count())
            frame[4 * (i ^ xmask) + p] = amplitude * sign * core[i]
    return frame


def cluster_ancilla(theta):
    """Tensor the pure five-qubit code with a weighted four-qubit line graph.

    Writing u=cos²(theta/2), the score is 2+8u−4u²+4u³. It decreases
    from 10 to 2 for 0≤theta≤pi. This follows by summing the squares of
    the four-qubit Pauli expectations. All terms involving a core Pauli vanish.
    """
    if not 0 <= theta <= pi:
        raise ValueError("Cluster phase must lie in [0,pi].")
    seed = np.zeros(32)
    seed[0] = 1
    indices = np.arange(32)
    # Project |00000> onto the +1 sectors of four cyclic XZZXI generators.
    for j in range(4):
        xmask = (1 << j) | (1 << ((j + 3) % 5))
        zmask = (1 << ((j + 1) % 5)) | (1 << ((j + 2) % 5))
        signs = np.array([(-1)**((int(i) & zmask).bit_count()) for i in indices])
        seed += signs * seed[indices ^ xmask]
    seed /= np.linalg.norm(seed)
    core = np.column_stack((seed, seed[::-1]))
    edges = np.array([sum(((i >> j) & 3) == 3 for j in range(3)) for i in range(16)])
    ancilla = np.exp(1j * theta * edges) / 4
    return np.kron(core, ancilla[:, None])


def _kramers_frame(even):
    """The seed has even parity, so its spin flip is its conjugate complement."""
    return np.column_stack((even, even[::-1].conj()))


def gnu_phase(theta):
    """Phase the weight-six amplitudes of the (3,3,1) GNU code in a 4+5 split.

    The logical words have supports {0,6} and {3,9}, with vanishing one-body
    magnetization. Time reversal makes each weight-two observable scalar.
    On the 20 cross-block pairs, the exchange coherence is multiplied by
    g=(exp(i theta)+4exp(2i theta)+2exp(3i theta))/7. The squared
    signature is 27/4 + (45/8)|g|², from 99/8 down to 2691/392.
    """
    if not 0 <= theta <= pi:
        raise ValueError("GNU phase must lie in [0,pi].")
    seed = np.zeros(512, dtype=complex)
    seed[0] = np.exp(-1j * END_ANGLE) / 2
    for i in range(512):
        if i.bit_count() == 6:
            pairs = comb((i & 15).bit_count(), 2)
            seed[i] = sqrt(3 / (4 * comb(9, 6))) * np.exp(1j * theta * pairs)
    return _kramers_frame(seed)


def _even_amplitudes(x):
    if not 0 <= x <= sqrt(END_X_SQUARED):
        raise ValueError("Kramers parameter is outside the certified branch.")
    b = 28 - 20*x**2 + 40*x**3*END_COSINE
    c = 343*x**2 - 14*x**4 - 25*x**6
    h = np.exp(1j * END_ANGLE) * sqrt(32 / (b + sqrt(b*b + 64*c)))
    amps = np.array([4/h - 5*x**3*h, -x, x*x*h, 1, 7*x*h])
    return amps / sqrt(np.dot(_EVEN_MULTIPLICITY, abs(amps)**2))


def kramers_family(x):
    """Continuous PI family from GNU to s=987/8−33√11.

    The entries a,b,c,d,e of _even_amplitudes are per-bitstring amplitudes
    of the five even weights. One-body detection against the spin flip is
    precisely ae+28bd+35c²=be+7cd=0 and
    |a|²+20|b|²+14|c|²−28|d|²−7|e|²=0. Substitution gives the first
    two identities and the defining quadratic for |h|² in the third.
    Weight-two detection follows from Kramers time-reversal symmetry.
    """
    amps = _even_amplitudes(x)
    seed = np.zeros(512, complex)
    for index in range(512):
        w = index.bit_count()
        if w % 2 == 0:
            seed[index] = amps[w // 2]
    return _kramers_frame(seed)


def kramers_score(x):
    """Use the two-site reduced density of the even logical word."""
    a = _even_amplitudes(x)
    r = sum(comb(7, k) * abs(a[(k+1)//2])**2 for k in (1, 3, 5, 7))
    z = sum(comb(7, k) * a[k//2] * a[1+k//2].conj() for k in (0, 2, 4, 6))
    return float(36 * ((1 - 4*r)**2 + 8*r**2 + 8*abs(z)**2))


def exact_frame(s):
    """Generate a detecting frame for any s in the proved interval [0,UPPER_SCORE]."""
    if not 0 <= s <= UPPER_SCORE:
        raise ValueError("Squared signature is outside the constructed interval.")
    if s <= 3:
        return two_flags(sqrt(s / (1 + sqrt(1+s))))
    if s <= 10:
        u = brentq(lambda t: 2 + 8*t - 4*t*t + 4*t**3 - s, 0, 1)
        return cluster_ancilla(2 * acos(sqrt(u)))
    if s <= GNU_SCORE:
        # |g|²=(17+24 cos(theta)+8 cos²(theta))/49.
        value = (s - 27/4) * 8/45
        cosine = (-24 + sqrt(576 - 32*(17 - 49*value))) / 16
        return gnu_phase(acos(np.clip(cosine, -1, 1)))
    end = sqrt(END_X_SQUARED)
    if s == UPPER_SCORE:
        return kramers_family(end)
    x = brentq(lambda t: kramers_score(t)-s, 0, end, xtol=1e-14)
    return kramers_family(x)


def verify_endpoint_identity():
    """Check the exact upper witness and branch domain symbolically in Q(√11)."""
    import sympy as sp

    X = (37 - 8 * sp.sqrt(11)) / 5
    Y = (169 + 60 * sp.sqrt(11)) / 581
    t = 16*X/Y + (25*X**2 + 14*X - 343)*Y + 20*X - 28
    # The prescribed cos(2 theta) lies strictly between -1 and 1.
    assert sp.simplify(1600 * X**3 - t*t).is_positive
    # For x² ≤ X, 343 − 14 x² − 25 x⁴ > 0.
    assert sp.simplify(343 - 14*X - 25*X**2).is_positive
    norm = 16*(7+X)*(1+7*Y)
    r = 7*X + 35*X*Y + 21 + 49*Y
    a = -4 - 21*Y + 49*Y/X
    b = Y*(5*X + 35)
    z2 = X/Y*(X*a*a + b*b + a*b*t/(20*X))
    s = 36*((norm-4*r)**2 + 8*r*r + 8*z2)/norm**2
    assert sp.simplify(s - (sp.Rational(987, 8) - 33*sp.sqrt(11))) == 0
