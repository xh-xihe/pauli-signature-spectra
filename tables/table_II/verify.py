"""Recount the archived cyclic-sector trials and check the new table example exactly."""
from collections import Counter
from functools import reduce
from itertools import combinations
import json
from pathlib import Path

import sympy as sp


def recount():
    results = Path(__file__).resolve().parent / "results"
    for path in sorted(results.glob("random_n3_cyclic_plus1_m*_1000samples*.json")):
        experiment = json.loads(path.read_text(encoding="utf-8"))
        counts = Counter()
        for record in experiment["records"]:
            r = record["result"]
            if not r["feasible"]:
                counts["no feasible frame found"] += 1
                continue
            if max(r["bestmin_kl"], r["bestmax_kl"]) > experiment["metadata"]["tol_kl"]:
                counts["endpoint failed"] += 1
            elif r["lam_max"] - r["lam_min"] <= 1e-3:
                counts["narrow"] += 1
            elif r["all_ok"]:
                counts["wide, all targets passed"] += 1
            else:
                counts["wide, some targets missed"] += 1
        assert sum(counts.values()) == len(experiment["records"]) == 1000
        print(path.name, dict(counts))


def verify_new_example():
    a, b = sp.symbols("a b", real=True)
    operators = {"I": sp.eye(2), "X": sp.Matrix([[0, 1], [1, 0]]),
                 "Y": sp.Matrix([[0, -sp.I], [sp.I, 0]]), "Z": sp.diag(1, -1)}

    def pauli(label):
        return reduce(sp.kronecker_product, (operators[p] for p in label))

    e = b / sp.sqrt(3)
    u = sp.Matrix([a, 0, 0, e, 0, e, e, 0])
    frame = u.row_join(pauli("XXX") * u)
    q = a**2 - b**2/3
    h = 2*a*b/sp.sqrt(3) + 2*b**2/3
    for label, coefficient in zip(("III", "XYI", "XZY", "YIZ", "IZZ", "XIX", "IXX"),
                                  (a**2+b**2, 0, 0, 0, q, h, h), strict=True):
        assert sp.simplify(frame.H * pauli(label) * frame - coefficient * sp.eye(2)) == sp.zeros(2)
    s = q**2 + 2*h**2
    for sign, value in [(-1, 0), (1, 2)]:
        assert sp.simplify(s.subs({a: sp.Rational(sign, 2), b: sp.sqrt(3)/2})) == value
    for group in (("XYI", "XZY", "IZZ", "XXI"), ("YIZ", "IXX")):
        for left, right in combinations(group, 2):
            assert pauli(left)*pauli(right) == -pauli(right)*pauli(left)
    print("Exact scalar compressions, scores 0 and 2, and both anticommuting groups verified.")


if __name__ == "__main__":
    recount()
    verify_new_example()
