"""Rational upper bounds for the nine-qubit rank-two distance-three squared signature.

Run with --verify to check the saved dual certificate using integer arithmetic.
The default search constructs a finite set of rational positive-semidefinite cuts.
"""

import argparse
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
import json

import numpy as np

N, K = 9, 2
IDENTITY = (N, 0, 0, 0, 0)
ZERO = (0, 0, 0, 0, 0)
OUT = Path(__file__).resolve().parent / "results" / "bounds_dual.json"


def canonical(t):
    return (t[0], *sorted(t[1:4]), t[4])


def multiply(p, q):
    res = {}
    for a, x in p.items():
        for b, y in q.items():
            c = tuple(i + j for i, j in zip(a, b))
            res[c] = res.get(c, 0) + x * y
    return {a: x for a, x in res.items() if x}


def powers(p):
    seq = [{ZERO: 1}]
    for _ in range(N):
        seq.append(multiply(seq[-1], p))
    return seq


def type_of(x, y):
    if not x:
        return 0 if not y else 1
    if not y:
        return 2
    return 3 if x == y else 4


class Model:
    def __init__(self):
        self.tuples = [
            (*t, N - sum(t)) for t in product(range(N + 1), repeat=4) if sum(t) <= N
        ]
        keys = sorted({canonical(t) for t in self.tuples if t[4] % 2 == 0})
        self.index = {key: i for i, key in enumerate(keys)}
        eye = np.eye(len(keys), dtype=int).astype(object)
        self.identity = eye[self.index[IDENTITY]]
        self.A = np.array(
            [
                comb(N, j) * 3**j * eye[self.index[(N - j, 0, 0, j, 0)]]
                for j in range(N + 1)
            ]
        )
        self.score = self.A[1] + self.A[2]
        self.eq = []
        self.rows = []
        self.blocks = []
        self.factors = []
        self.add_enumerators()
        self.add_fourier_equations()
        self.add_blocks()

    def add_enumerators(self):
        kres = np.array(
            [
                [
                    sum(
                        (-1) ** l * 3 ** (j - l) * comb(r, l) * comb(N - r, j - l)
                        for l in range(j + 1)
                        if l <= r and j - l <= N - r
                    )
                    for r in range(N + 1)
                ]
                for j in range(N + 1)
            ]
        )
        differences = K * kres @ self.A - 2**N * self.A
        self.eq.extend(differences[:3])
        self.rows.extend(self.A[1:])
        self.rows.extend(differences[3:])
        self.rows.extend((kres * [(-1) ** r for r in range(N + 1)]) @ self.A)

    def add_fourier_equations(self):
        # F Gamma F is evaluated on a fixed pair of Paulis. Each local pair
        # contributes one of five signed generating polynomials.
        units = [tuple(int(j == i) for j in range(5)) for i in range(5)]
        local = []
        for p, q in [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]:
            poly = {}
            for a, b in product(range(4), repeat=2):
                u = units[type_of(a, b)]
                sign = (-1) ** (
                    (p != 0 and a != 0 and p != a) + (q != 0 and b != 0 and q != b)
                )
                poly[u] = poly.get(u, 0) + sign
            local.append(powers(poly))
        for t in self.tuples:
            _, a, b, c, d = t
            low = sum(w < 3 for w in (a + c + d, b + c + d, a + b + d))
            if low < 2 and not (d % 2 and low):
                continue
            transform = {ZERO: 1}
            for poly, count in zip(local, t):
                transform = multiply(transform, poly[count])
            eq = np.zeros(len(self.index), dtype=object)
            for u, value in transform.items():
                if u[4] % 2 == 0:
                    eq[self.index[canonical(u)]] += K * K * value
            if d % 2 == 0:
                eq[self.index[canonical(t)]] -= 4**N
            if eq.any():
                self.eq.append(eq)
        # Only proportional or exactly duplicate equations are removed here.
        clean = {}
        for row in self.eq:
            common = np.gcd.reduce(row)
            if common:
                reduced = row // common
                if reduced[np.flatnonzero(reduced)[0]] < 0:
                    reduced = -reduced
                clean[tuple(reduced)] = reduced
        self.eq = list(clean.values())

    def add_blocks(self):
        # Exact congruence of the (k,a) Terwilliger block by
        # diag_u sqrt(binomial(m,u)*3^(m-u)), m=N-k-2a.
        std = powers({(0, 0, 0, 1, 0): 1, (0, 0, 0, 0, 1): -1})
        det = powers({(1, 0, 0, 1, 0): 1, (1, 0, 0, 0, 1): 2, (0, 1, 1, 0, 0): -3})
        for a in range(N // 2 + 1):
            for k in range(N - 2 * a + 1):
                m = N - 2 * a - k
                pref = multiply(std[k], det[a])
                size = m + 1
                gram = np.zeros((len(self.index), size, size), dtype=object)
                diagonal = gram.copy()
                for u, v in product(range(size), repeat=2):
                    for j in range(max(0, u + v - m), min(u, v) + 1):
                        coeff = (
                            comb(m, v) * comb(v, j) * comb(m - v, u - j) * 3 ** (m - j)
                        )
                        for l in range(j + 1):
                            t = (m - u - v + j, v - j, u - j, j - l, l)
                            c = coeff * comb(j, l) * 2**l
                            for p, alpha in pref.items():
                                label = tuple(ti + pi for ti, pi in zip(t, p))
                                if label[4] % 2:
                                    continue
                                index = self.index[canonical(label)]
                                gram[index, u, v] += c * alpha
                                if label[1] == label[2] == label[4] == 0:
                                    diagonal[index, u, v] += (2**N // K) * c * alpha
                assert np.array_equal(gram, gram.transpose(0, 2, 1))
                factor = np.sqrt([comb(m, u) * 3 ** (m - u) for u in range(size)])
                for matrix in [gram, diagonal - gram]:
                    self.blocks.append(matrix)
                    self.factors.append(factor)

    def cut(self, spec):
        if isinstance(spec, int):
            return self.rows[spec].astype(object)
        matrix = self.blocks[spec[0]].astype(object)
        v = np.array(spec[1:], dtype=object)
        return (matrix @ v) @ v


def verify(model, proof):
    if not isinstance(proof["scale"], int) or proof["scale"] <= 0:
        raise ValueError("Dual multiplier denominator must be a positive integer")
    c = model.score.astype(object) * proof["scale"]
    for index, weight in proof["equalities"]:
        c += weight * model.eq[index].astype(object)
    for spec, weight in proof["inequalities"]:
        if weight < 0:
            raise ValueError("negative dual multiplier")
        c += weight * model.cut(spec)
    # All orbit variables have absolute value at most one, and x_000=1.
    ident = model.index[IDENTITY]
    constant = c[ident]
    c[ident] = 0
    upper = Fraction(int(constant + sum(abs(c))), proof["scale"])
    return upper


def solve(model, steps, output):
    from scipy.linalg import qr
    from scipy.optimize import linprog

    eq = np.asarray(model.eq, dtype=float)
    floating_blocks = [b.astype(float) for b in model.blocks]
    sel = qr(eq.T / np.linalg.norm(eq, axis=1), pivoting=True, mode="economic")[2]
    # Keep independent equalities to the LP solver's precision. Every retained
    # row is exact; the final certificate does not rely on this rank decision.
    rank = np.linalg.matrix_rank(eq / np.linalg.norm(eq, axis=1)[:, None], tol=1e-10)
    sel = sel[:rank]
    eq = eq[sel]
    eqscale = np.max(abs(eq), axis=1)
    Aeq = np.vstack([eq / eqscale[:, None], model.identity])
    beq = np.r_[np.zeros(rank), 1.0]
    specs = []
    rows = []
    scales = []

    def add(spec):
        raw = model.cut(spec)
        norm = max(abs(raw))
        if norm:
            specs.append(spec)
            scales.append(norm)
            rows.append(np.asarray(raw / float(norm), dtype=float))

    for j in range(len(model.rows)):
        add(j)
    for j, b in enumerate(model.blocks):
        for v in np.eye(b.shape[1], dtype=int):
            add([j, *v.tolist()])
    best = verify(model, json.loads(output.read_text())) if output.exists() else None
    for it in range(steps):
        res = linprog(
            -model.score,
            A_ub=-np.array(rows),
            b_ub=np.zeros(len(rows)),
            A_eq=Aeq,
            b_eq=beq,
            bounds=(-1, 1),
            method="highs-ds",
            options={
                "dual_feasibility_tolerance": 1e-9,
                "primal_feasibility_tolerance": 1e-9,
            },
        )
        if not res.success:
            raise ArithmeticError(res.message)
        scale = 10**22
        weights = [round(-v * scale / s) for v, s in zip(res.ineqlin.marginals, scales)]
        eqw = [round(v * scale / s) for v, s in zip(res.eqlin.marginals[:-1], eqscale)]
        proof = {
            "scale": scale,
            "equalities": [[int(i), w] for i, w in zip(sel, eqw) if w],
            "inequalities": [[spec, w] for spec, w in zip(specs, weights) if w],
        }
        upper = verify(model, proof)
        if best is None or upper < best:
            best = upper
            proof["upper_fraction"] = str(best)
            output.write_text(json.dumps(proof, separators=(",", ":")) + "\n")
            if it % 5 == 0 or it < 4:
                print(it, float(upper), -res.fun, len(rows), flush=True)
        # Drop inactive historical cuts, preserving recent cuts and the
        # envelope constraints. This affects the search only.
        if len(rows) > 550:
            keep = [
                i
                for i, s in enumerate(specs)
                if isinstance(s, int)
                or res.ineqlin.marginals[i] < -1e-9
                or i >= len(rows) - 70
            ]
            specs[:] = [specs[i] for i in keep]
            rows[:] = [rows[i] for i in keep]
            scales[:] = [scales[i] for i in keep]
        added = 0
        for j, (b, factor) in enumerate(zip(floating_blocks, model.factors)):
            h = np.einsum("k,kij->ij", res.x, b) / (factor[:, None] * factor)
            eigen, vec = np.linalg.eigh(h)
            for p in np.flatnonzero(eigen < -1e-8):
                v = vec[:, p] / factor
                v = np.rint(10000 * v / max(abs(v))).astype(int)
                add([j, *v.tolist()])
                added += 1
        if not added:
            break
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    model = Model()
    if args.verify:
        proof = json.loads(args.output.read_text())
        answer = verify(model, proof)
        assert str(answer) == proof["upper_fraction"]
    else:
        if args.steps < 1:
            parser.error("--steps must be positive")
        answer = solve(model, args.steps, args.output)
    print("Certified upper bound on A1+A2:", answer, "≈", float(answer))
