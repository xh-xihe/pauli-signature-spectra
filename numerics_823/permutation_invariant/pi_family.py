"""Certified one-parameter family of eight-qubit distance-three Dicke codes.

Run with --verify to check the entire path using exact integer and rational
arithmetic. Run with --t T to evaluate the codewords at a parameter value.
See pi_family_proof.md for conventions and the proof of the certificate.
"""

import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

NODES = Path(__file__).resolve().parent.parent / "results" / "pi_family_nodes.json"
SCALE = 10**14
RADIUS = Fraction(1, 10000)
PARAM = 13  # x[13] = Im(z_7) = -t
FREE = [i for i in range(15) if i != PARAM]


def quadratic_forms():
    # For each complex form, construct the real symmetric Hessian of its
    # real and imaginary parts. A coordinate z_w is real when w is 0, 1 or 2.
    def entry(a, b, parity_a, parity_b):
        real = np.zeros((15, 15), dtype=int)
        imag = np.zeros_like(real)
        for k in range(7):
            i, j = a + k, b + k
            if i % 2 != parity_a or j % 2 != parity_b:
                continue
            m = comb(6, k)
            real[i, j] += m
            if i >= 3 and j >= 3:
                real[6 + i, 6 + j] += m
            if i >= 3:
                imag[6 + i, j] -= m
            if j >= 3:
                imag[i, 6 + j] += m
        return np.stack((real + real.T, imag + imag.T))

    forms = []
    for a, b in [(0, 0), (1, 1), (2, 2), (0, 2)]:
        real, imag = entry(a, b, 0, 0) - entry(a, b, 1, 1)
        forms.append(real)
        if a != b:
            forms.append(imag)
    for a, b in [(0, 1), (1, 0), (1, 2), (2, 1)]:
        forms.extend(entry(a, b, 0, 1))
    norm = np.zeros((15, 15), dtype=int)
    for w in range(0, 9, 2):
        norm[w, w] = 2 * comb(8, w)
        if w >= 3:
            norm[6 + w, 6 + w] = 2 * comb(8, w)
    forms.append(norm)
    c = np.zeros(14, dtype=int)
    c[-1] = 1
    return np.array(forms), c


def load_nodes():
    rows = json.loads(NODES.read_text())
    if len(rows) != 191 or any(
        len(row) != 15
        or any(type(x) is not int for x in row)
        or row[PARAM] != -i * (SCALE // 1000)
        for i, row in enumerate(rows)
    ):
        raise ValueError("Invalid rational interpolation nodes")
    return rows


def exact_inverse_numerator(matrix):
    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix

    inverse, denominator = DomainMatrix.from_list(matrix.tolist(), ZZ).inv_den()
    numerator = np.asarray(inverse.to_list(), dtype=object)
    if denominator < 0:
        numerator, denominator = -numerator, -denominator
    return numerator, int(denominator)


def verify_cell(left, right, forms, c):
    # Each node is stored with denominator SCALE. P=U/V is the exact
    # inverse of the free-variable Jacobian at the midpoint.
    J = (forms @ (left + right))[:, FREE]
    numerator, V = exact_inverse_numerator(J)
    U = 2 * SCALE * numerator
    M = np.tensordot(U, forms, axes=1)
    constant = 2 * SCALE**2 * (U @ c)
    residual = max(max(abs((M @ x) @ x - constant)) for x in (left, right))
    d = right - left
    bend = max(abs((M @ d) @ d))
    eta = Fraction(int(4 * residual + bend), 8 * V * SCALE**2)
    identity = np.eye(14, dtype=int).astype(object) * (V * SCALE)
    slopes = max(
        max(abs(identity - (M @ x)[:, FREE]).sum(axis=1)) for x in (left, right)
    )
    curvature = max(abs(M[:, FREE][:, :, FREE]).sum(axis=(1, 2)))
    lipschitz = Fraction(int(slopes), V * SCALE) + RADIUS * Fraction(int(curvature), V)
    if lipschitz >= 1 or eta + lipschitz * RADIUS >= RADIUS:
        raise ArithmeticError("The cell failed the uniform contraction test")
    return eta, lipschitz


def check_anchor(bounds, rows):
    # The parameter may be algebraic. Bound the chord coordinatewise at
    # both ends of its enclosing rational t interval.
    lo, hi = -bounds[PARAM][1], -bounds[PARAM][0]
    if not 0 <= lo <= hi <= Fraction(19, 100):
        raise ArithmeticError("Anchor parameter outside the verified domain")
    cell = min(int(lo * 1000), len(rows) - 2)
    if hi * 1000 > cell + 1:
        raise ArithmeticError("Anchor not enclosed in a single cell")
    distances = []
    for j in FREE:
        start = Fraction(rows[cell][j], SCALE)
        delta = Fraction(rows[cell + 1][j] - rows[cell][j], SCALE)
        chord = [start + (1000 * t - cell) * delta for t in (lo, hi)]
        distances.append(
            max(abs(bounds[j][0] - max(chord)), abs(bounds[j][1] - min(chord)))
        )
    distance = max(distances)
    if distance >= RADIUS:
        raise ArithmeticError("Exact anchor outside the uniqueness box")
    return cell, distance


def three_site_cross_bound(left, right):
    """Upper-bound Re of the logical cross reduction's (000,111) entry."""
    radius = int(RADIUS * SCALE)
    lo = np.minimum(left, right) - radius
    hi = np.maximum(left, right) + radius

    def product_upper(i, j):
        return max(a * b for a in (lo[i], hi[i]) for b in (lo[j], hi[j]))

    total = 0
    for k in (0, 2, 4):
        term = product_upper(k, k + 3)
        if k >= 3:
            term += product_upper(k + 6, k + 9)
        total += comb(5, k) * term
    return Fraction(int(total), SCALE**2)


def verify():
    from pi_family_anchors import aab_box, high_box, verify_aab

    verify_aab()
    H, c = quadratic_forms()
    H = H.astype(object)
    rows = load_nodes()
    points = np.asarray(rows, dtype=object)
    worst_residual = worst_lipschitz = worst_image = Fraction(0)
    cross_bounds = []
    for i, (left, right) in enumerate(zip(points, points[1:])):
        try:
            residual, lipschitz = verify_cell(left, right, H, c)
        except (ArithmeticError, ValueError) as exc:
            raise ArithmeticError(f"Verification failed on cell {i}") from exc
        worst_residual = max(worst_residual, residual)
        worst_lipschitz = max(worst_lipschitz, lipschitz)
        worst_image = max(worst_image, residual + RADIUS * lipschitz)
        cross_bounds.append(three_site_cross_bound(left, right))
    # These simpler decimal inequalities are used in the written proof.
    assert worst_residual < Fraction(4, 100000)
    assert worst_lipschitz < Fraction(1, 3)
    assert worst_image < Fraction(8, 100000)
    assert max(cross_bounds) < -Fraction(1, 10)
    print(f"Verified {len(rows)-1} rational cells, radius {float(RADIUS):.1e}.")
    print(
        f"Maximum defect {float(worst_residual):.10g}, Lipschitz bound "
        f"{float(worst_lipschitz):.10g}, self-map radius {float(worst_image):.10g}."
    )
    print(
        f"Three-site logical cross entry has real part <= {float(max(cross_bounds)):.10g}."
    )
    for name, bounds in [("high code", high_box()), ("AAB code", aab_box())]:
        cell, distance = check_anchor(bounds, rows)
        print(
            f"{name} belongs to cell {cell}, distance from interpolant <= {float(distance):.10g}."
        )


def evaluate(t):
    if not 0 <= t <= 0.19:
        raise ValueError("t must lie in [0, 0.19]")
    points = np.array(load_nodes(), dtype=float) / SCALE
    i = min(int(1000 * t), len(points) - 2)
    a, b = points[i : i + 2]
    H, c = quadratic_forms()
    x = a + (1000 * t - i) * (b - a)
    x[PARAM] = -t
    mid_jacobian = (H @ ((a + b) / 2))[:, FREE]
    for _ in range(50):
        f = ((H @ x) @ x) / 2 - c
        if max(abs(f)) < 2e-15:
            break
        x[FREE] -= np.linalg.solve(mid_jacobian, f)
    else:
        raise ArithmeticError("Floating-point evaluator did not converge")
    z = x[:9].astype(complex)
    z[3:] += 1j * x[9:]
    dicke = np.zeros((9, 2), complex)
    for w in range(9):
        dicke[w, w % 2] = np.sqrt(comb(8, w)) * z[w]
    return dicke


def parameter_for_score(target):
    """Invert the continuous squared signature on the certified segment by bracketing."""
    from math import sqrt
    from scipy.optimize import brentq
    from pi_model import Eval, pack

    model = Eval()

    def score(t):
        return -model.f(pack(evaluate(t)))

    end = 157 * sqrt(19) / 3610
    high = score(0.0)
    if not 68 / 7 <= target <= high:
        raise ValueError(f"Squared signature must be between 68/7 and {high:.16g}.")
    if target == high:
        return 0.0
    if abs(target - 68 / 7) < 2e-14:
        return end
    return brentq(lambda t: score(t) - target, 0.0, end, xtol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--t", type=float, help="Parameter -Im(z_7)")
    mode.add_argument(
        "--s", type=float, help="Prescribed squared signature on the upper segment"
    )
    parser.add_argument("--out", type=Path, help="Optional output for --t")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        from pi_model import full_check

        t = args.t if args.t is not None else parameter_for_score(args.s)
        dicke = evaluate(t)
        frame, A, error = full_check(dicke)
        if error > 1e-11 or (args.s is not None and abs(args.s - sum(A)) > 1e-11):
            raise ArithmeticError("Full-space verification of the output code failed")
        print(f"s={sum(A):.16g}, full Pauli/normalization residual={error:.3g}")
        if args.out:
            np.savez_compressed(args.out, frame=frame, dicke=dicke, s=sum(A), t=t)
