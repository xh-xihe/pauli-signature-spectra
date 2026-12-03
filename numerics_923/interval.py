"""Two elementary exact families covering the scalar range [0, 987/8 - 33 sqrt(11)].

Use --s to export codewords and --verify to check the physical codes and the formulas.
"""

import argparse
from itertools import combinations
from math import comb, sqrt
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numerics_823.pauli_search import verify

HIGH = 987 / 8 - 33 * sqrt(11)
LOW = 10 / 3
ZZ = 5 / 4 - sqrt(11) / 3
DOT = -3 + 3 * ZZ


def pure_five():
    """Prepare the +1 logical Z word by projecting |00000> onto the cyclic stabilizers."""
    q = np.arange(32)
    v = np.zeros(32)
    v[0] = 1
    for g in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"):
        x = sum(1 << i for i, op in enumerate(g) if op == "X")
        z = sum(1 << i for i, op in enumerate(g) if op == "Z")
        signs = np.array([(-1) ** (int(i) & z).bit_count() for i in q])
        v = v + (signs * v)[q ^ x]
    v /= np.linalg.norm(v)
    return np.column_stack([v, v[::-1]])


def flagged(x):
    """0<=x<=1 is the common Z expectation before the four disjoint CNOTs."""
    flags = np.arange(16)
    amp = np.array(
        [
            sqrt((1 + x) / 2) ** (4 - i.bit_count())
            * sqrt((1 - x) / 2) ** i.bit_count()
            for i in range(16)
        ]
    )
    phase = np.array([(-1) ** (((i & 3) == 3) + ((i & 12) == 12)) for i in range(16)])
    core = pure_five()
    out = np.empty((16, 32, 2), complex)
    for i in flags:
        out[i] = amp[i] * phase[i] * core[np.arange(32) ^ i]
    return out.reshape(512, 2)


def time_reverse(vector):
    """Spin reversal (iY)^tensor 9 followed by complex conjugation, up to global sign."""
    signs = np.array([(-1) ** i.bit_count() for i in range(512)])
    return signs * vector[::-1].conj()


def high_frame():
    r = (4 + 9 * sqrt(11)) / 25
    a = 1 / sqrt(1 + 8 * r / 5 + r * r)
    coefficients = {1: a, 4: a * sqrt(8 * r / 5), 7: a * r}
    u = np.zeros(512, complex)
    for i in range(512):
        w = i.bit_count()
        if w in coefficients:
            u[i] = coefficients[w] / sqrt(comb(9, w))
    # Global phase chosen so the second Dicke word has signs (-,+,-).
    return np.column_stack([u, -time_reverse(u)])


def chiral_frame():
    omega = np.exp(2j * np.pi / 3)
    chiral = np.zeros(8, complex)
    chiral[[1, 2, 4]] = np.array([1, omega, omega**2]) / sqrt(3)
    triple = np.kron(chiral, np.kron(chiral, chiral))
    u = (triple + triple[::-1]) / sqrt(2)
    return np.column_stack([u, -time_reverse(u)])


def bridge(t):
    """Physical-space interpolation. Each logical column has norm one."""
    return sqrt(t) * high_frame() + sqrt(1 - t) * chiral_frame()


def bridge_score(t):
    return (1 - t) ** 2 * LOW + 2 * t * (1 - t) * DOT + t * t * HIGH


def code_for_score(s):
    if not 0 <= s <= HIGH:
        raise ValueError(f"Squared signature must lie between zero and {HIGH:.15g}")
    if s <= 10:
        # Two disjoint CZ pairs on the four flags give s = 8x^2 + 2x^4.
        u = s / (4 + sqrt(16 + 2 * s))
        return flagged(sqrt(u))
    # The increasing branch of the exact quadratic.
    a = HIGH + LOW - 2 * DOT
    b = LOW - DOT
    t = (b + sqrt(b * b + a * (s - LOW))) / a
    return bridge(min(1.0, t))


def verify_families():
    import sympy as sp

    # Squared Dicke coefficients of the high endpoint. Check the moments
    # by direct hypergeometric counts on three fixed subsets of sizes 1,2,3.
    r = (4 + 9 * sp.sqrt(11)) / 25
    a2 = 1 / (1 + 8 * r / 5 + r * r)
    probabilities = (a2, a2 * 8 * r / 5, a2 * r * r)
    moments = []
    for k in (1, 2, 3):
        moment = sum(
            p * sum((-1) ** j * comb(w, j) * comb(9 - w, k - j) for j in range(k + 1))
            for p, w in zip(probabilities, (1, 4, 7))
        ) / comb(9, k)
        moments.append(sp.simplify(moment))
    z = sp.Rational(5, 4) - sp.sqrt(11) / 3
    assert moments == [0, z, sp.Rational(131, 252) - sp.sqrt(11) / 7]
    assert sp.simplify(5 * probabilities[1] - 8 * a2 * r) == 0
    assert (
        sp.simplify(
            36 * (z * z + (1 - z) ** 2 / 2) - (sp.Rational(987, 8) - 33 * sp.sqrt(11))
        )
        == 0
    )
    print("Exact Dicke KL identities, three-body witness and endpoint score verified.")
    f, g = high_frame(), chiral_frame()
    for name, frame in (("high", f), ("chiral", g)):
        print(name, verify(frame))
    # Independent RDM cross checks verify that every linear combination of
    # the two frames compresses the same way as the corresponding convex mixture.
    error = 0.0
    ft, gt = [frame.reshape((2,) * 9 + (2,)) for frame in (f, g)]
    for pair in combinations(range(9), 2):
        arrays = [np.moveaxis(v, pair, (0, 1)).reshape(4, -1, 2) for v in (ft, gt)]
        cross = np.einsum("aui,buj->ijab", arrays[0].conj(), arrays[1])
        error = max(error, np.max(abs(cross)))
    print("Maximum cross-reduction entry", error)
    assert error < 1e-12
    grid = [(flagged(x), 8 * x * x + 2 * x**4) for x in np.linspace(0, 1, 19)]
    grid += [(bridge(t), bridge_score(t)) for t in np.linspace(0, 1, 25)]
    grid += [(code_for_score(s), s) for s in np.linspace(0, HIGH, 31)]
    for frame, s in grid:
        m = verify(frame)
        assert max(m["max_kl"], m["orthogonality"], abs(m["s"] - s)) < 1e-11, (s, m)
    print(f"Verified {len(grid)} codes and predicted scores.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--s", type=float)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.verify:
        verify_families()
    else:
        frame = code_for_score(args.s)
        result = verify(frame)
        if (
            max(abs(result["s"] - args.s), result["max_kl"], result["orthogonality"])
            > 1e-10
        ):
            raise ArithmeticError("Physical verification failed")
        print(result)
        if args.out:
            np.savez_compressed(args.out, frame=frame, **result)
