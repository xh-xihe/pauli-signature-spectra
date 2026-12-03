"""Exact endpoints for the parity chart of eight-qubit permutation-invariant codes.

Each logical amplitude z_w is the amplitude of *one computational string* of
weight w. Logical zero uses even weights and logical one uses odd weights.
Vectors are ordered Re(z_0),...,Re(z_8),Im(z_3),...,Im(z_8), with z_0,z_1,z_2
positive real. The parameter for this chart is -Im(z_7).
"""

from contextlib import redirect_stdout
from fractions import Fraction
from functools import cache
from io import StringIO
from math import comb, isqrt
from pathlib import Path
from runpy import run_path


def _multiply(left, right):
    """Multiply a + b i/sqrt(14) in rational coordinates."""
    a, b = left
    c, d = right
    return a * c - b * d / 14, a * d + b * c


@cache
def _aab_radicals():
    """Return each chart coordinate as (rational numerator, squared denominator)."""
    # The canonical eight-qubit AAB words have support on Dicke weights
    # (0,6) and (2,8). The equatorial half turn sigma_phi, phi=pi/12,
    # exchanges them with phases exp(+-4i phi). Take the logical +/- words
    # (c0 +/- exp(-4i phi)c1)/sqrt(2), then apply H diag(1,exp(-i phi))
    # to every qubit. Walsh transformation gives K_6(w)=(-1)^w K_2(w).
    # The surviving parity amplitude is f_w/(8 sqrt(6)), with
    # f_w=1+i d_w/sqrt(14), d_w=(-1)^(w+1) K_2(w).
    d = [Fraction((-1) ** (w + 1) * ((8 - 2 * w) ** 2 - 8), 2) for w in range(9)]
    norm2 = [1 + v * v / 14 for v in d]
    one = Fraction(1)
    step = _multiply((one, -d[2]), (one, d[0]))
    real = []
    imag = []
    for w in range(9):
        p, k = w % 2, w // 2
        # z'_w = z_w g_p h^k, with g_p=conj(z_p)/|z_p| and
        # h=conj(z_2) z_0/(|z_2||z_0|). These are logical phases and
        # a collective Z rotation, which preserve all KL equations.
        a, b = _multiply((one, d[w]), (one, -d[p]))
        for _ in range(k):
            a, b = _multiply((a, b), step)
        denominator2 = 384 * norm2[p] * (norm2[2] * norm2[0]) ** k
        real.append((a, denominator2))
        imag.append((b, 14 * denominator2))
    assert all(b == 0 for b, _ in imag[:3])
    assert all(a > 0 for a, _ in real[:3])
    return tuple(real + imag[3:])


def _sqrt_interval(square, digits):
    """Outward-round the positive square root using exact integer arithmetic."""
    scale = 10**digits
    n, d = square.numerator * scale**2, square.denominator
    m = isqrt(n // d)
    return Fraction(m, scale), Fraction(m + (m * m * d != n), scale)


def aab_box(digits=30):
    """Return 15 rational interval pairs enclosing the exact AAB chart vector."""
    if digits < 0:
        raise ValueError("digits must be nonnegative")
    box = []
    for a, den in _aab_radicals():
        lo, hi = _sqrt_interval(a * a / den, digits)
        box.append((lo, hi) if a >= 0 else (-hi, -lo))
    return box


def aab_exact():
    """Return the 15 chart coordinates as SymPy real algebraic numbers."""
    import sympy as sp

    return [
        sp.radsimp(sp.Rational(a) / sp.sqrt(sp.Rational(den)))
        for a, den in _aab_radicals()
    ]


@cache
def _certified_real_box():
    # Run the original exact contraction and objective enclosure on *its*
    # center. This preserves the identification with the certified score.
    with redirect_stdout(StringIO()):
        proof = run_path(str(Path(__file__).with_name("pi_certificate.py")))
    radius = Fraction(proof["r"])
    centers = [Fraction(v) for v in proof["v"]]
    return [(v - radius, v + radius) for v in centers] + [
        (Fraction(0), Fraction(0))
    ] * 6


def high_box(digits=30):
    """Enclose the real certified high-scoring anchor, rounded outward in decimal.

    Its first nine coordinates have a certified radius of 10^-26 about the
    refined rational center. The remaining six imaginary coordinates vanish.
    """
    if digits < 0:
        raise ValueError("digits must be nonnegative")
    scale = 10**digits
    return [
        (
            Fraction((a * scale).__floor__(), scale),
            Fraction((b * scale).__ceil__(), scale),
        )
        for a, b in _certified_real_box()
    ]


def verify_aab():
    """Check normalization, KL equations and the AAB squared score exactly."""
    import sympy as sp

    values = aab_exact()
    im = [sp.S.Zero] * 3 + values[9:]
    z = [r + sp.I * i for r, i in zip(values[:9], im)]

    def reduced(a, b, p, q):
        return sp.simplify(
            sum(
                comb(6, k) * z[k + a] * sp.conjugate(z[k + b])
                for k in range(7)
                if (k + a) % 2 == p and (k + b) % 2 == q
            )
        )

    rho = sp.Matrix(
        4, 4, lambda a, b: reduced(int(a).bit_count(), int(b).bit_count(), 0, 0)
    )
    for a in range(3):
        for b in range(3):
            assert sp.simplify(reduced(a, b, 0, 0) - reduced(a, b, 1, 1)) == 0
            assert reduced(a, b, 0, 1) == 0
    assert sp.simplify(sp.trace(rho) - 1) == 0
    paulis = [
        sp.eye(2),
        sp.Matrix([[0, 1], [1, 0]]),
        sp.Matrix([[0, -sp.I], [sp.I, 0]]),
        sp.diag(1, -1),
    ]
    s = sum(
        (8 if j == 0 else 28)
        * sp.trace(rho * sp.kronecker_product(paulis[i], paulis[j])) ** 2
        for i in range(1, 4)
        for j in range(4)
    )
    assert sp.simplify(s - sp.Rational(68, 7)) == 0
    return sp.Rational(68, 7)


if __name__ == "__main__":
    print("Verified AAB squared signature", verify_aab())
    print("AAB chart parameter enclosure", tuple(-v for v in reversed(aab_box()[13])))
    print("Certified high chart parameter enclosure", high_box()[13])
