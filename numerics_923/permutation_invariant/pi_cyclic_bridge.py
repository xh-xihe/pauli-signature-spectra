"""Exact high-score Dicke code and cyclic deformation for nine qubits.

The first logical word has weights 1,4,7. Its time reverse has weights
2,5,8. Code amplitudes are constant within each cyclic shift orbit.
"""
import argparse
from itertools import combinations, product
import json
from math import comb
from pathlib import Path

import numpy as np
import sympy as sp

N = 9
DIM = 2**N
BITS = np.arange(DIM)
WEIGHT = np.array([int(i).bit_count() for i in BITS])
FOUR = np.flatnonzero(WEIGHT == 4).tolist()
MARKED = {((mask << k) | (mask >> (N-k))) & (DIM-1)
          for mask in (15, 51, 75, 85) for k in range(N)}
ALLOC = (324, 252, 54)


def frame(theta):
    """Normalized physical frame. The angle runs from zero through pi."""
    if not 0 <= theta <= np.pi:
        raise ValueError("theta must lie in [0,pi]")
    phase = np.exp(1j*theta)
    g = (18 + 14*phase + 3*phase**2)/35
    ratio = 8/(5*abs(g))
    r = (ratio + np.sqrt(ratio**2 + 140))/10
    a = 1/np.sqrt(1 + ratio*r + r*r)
    first = np.zeros(DIM, dtype=complex)
    for w, amplitude in ((1, a), (4, a*np.sqrt(ratio*r)), (7, a*r)):
        first[WEIGHT == w] = amplitude/np.sqrt(comb(N, w))
    first[WEIGHT == 4] *= np.exp(-0.5j*np.angle(g))
    first[list(MARKED)] *= phase
    # iY time reversal on each qubit, up to a global logical phase.
    second = first[::-1].conj()*(-1)**(N-WEIGHT)
    return np.column_stack((first, second))


def measure(V):
    """Evaluate all 351 nonidentity weight-one and weight-two compressions."""
    en = np.zeros(3)
    orth = float(np.max(abs(V.conj().T@V - np.eye(2))))
    residual = 0.
    for w in (1, 2):
        for sites in combinations(range(N), w):
            for pauli in product("XYZ", repeat=w):
                flip = sum((p != "Z") << j for j, p in zip(sites, pauli))
                z = sum((p != "X") << j for j, p in zip(sites, pauli))
                src = BITS ^ flip
                signs = np.array([(-1)**((int(i)&z).bit_count()) for i in src])
                ev = (1j**pauli.count("Y")*signs)[:,None]*V[src]
                gram = V.conj().T@ev
                alpha = gram.trace().real/2
                en[w] += alpha*alpha
                residual = max(residual, float(np.max(abs(gram-alpha*np.eye(2)))))
    return dict(A1=en[1], A2=en[2], s=sum(en), max_kl=residual, orthogonality=orth)


def exact_endpoints():
    # For X_i + iY_i, only disjoint weight-four subsets of the eight
    # remaining sites contribute to the quadratic self-pairing at weight 4.
    counts = [0, 0, 0]
    for s in FOUR:
        for t in FOUR:
            if not s&t:
                counts[int(s in MARKED)+int(t in MARKED)] += 1
    assert tuple(counts) == ALLOC
    assert len(MARKED) == 36
    # Ordered pair overlap divided by 630 equals g. |g| >= 1/35.
    assert tuple(c//18 for c in counts) == (18, 14, 3)
    zs = [1-2*(m in MARKED) for m in range(DIM)]
    exchange = []
    for dist in range(1, 5):
        move = 1 << dist
        exchange.append(sum(zs[s]*zs[s ^ 1 ^ move]
                            for s in FOUR if s&1 and not s&move))
    assert exchange == [3, 3, -1, 3]
    scores = []
    for g, exchange_moments in [(sp.Integer(1), [35]*4), (sp.Rational(1,5), exchange)]:
        r = sp.simplify((8/(5*g) + sp.sqrt((8/(5*g))**2+140))/10)
        a2 = sp.simplify(1/(1+8*r/(5*g)+r*r))
        b2, c2 = sp.simplify(a2*8*r/(5*g)), sp.simplify(a2*r*r)
        assert sp.simplify(7*a2+b2-5*c2) == 0
        assert sp.simplify(5*g*b2-8*a2*r) == 0
        zz = (49*a2+b2+25*c2-9)/72
        # With fixed residue classes modulo three only exchange coherence
        # (01 <-> 10) survives in each individual two-qubit reduced state.
        h = [a2/9 + 7*c2/36 + b2*n/126 for n in exchange_moments]
        scores.append(sp.simplify(36*zz**2 + 72*sum(v**2 for v in h)))
    assert sp.simplify(scores[0]-(sp.Rational(987,8)-33*sp.sqrt(11))) == 0
    assert sp.simplify(scores[1]-(sp.Rational(299333,113400)-3299*sp.sqrt(51)/14175)) == 0
    assert scores[1] < 1
    return scores, counts, exchange


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores, counts, exchange = exact_endpoints()
    rows = []
    for angle in np.linspace(0, np.pi, 17):
        V = frame(angle)
        metrics = measure(V)
        assert max(metrics["max_kl"], metrics["orthogonality"]) < 1e-12
        rows.append(dict(theta=angle, **metrics))
    assert max(abs(rows[i]["s"]-float(score)) for i,score in zip([0,-1], scores)) < 3e-13
    V = frame(0)
    dicke = np.array([V[np.flatnonzero(WEIGHT == w)[0]]*np.sqrt(comb(N,w)) for w in range(N+1)])
    np.savez_compressed(args.out/"pi_exact_upper_923.npz", frame=V, dicke=dicke, s=float(scores[0]))
    np.savez_compressed(args.out/"pi_cyclic_low_923.npz", frame=frame(np.pi), s=float(scores[1]))
    data = dict(upper=str(scores[0]), lower=str(scores[1]), masks=[15,51,75,85],
                ordered_disjoint_counts=counts, signed_exchange_counts=exchange, samples=rows)
    (args.out/"pi_cyclic_bridge.json").write_text(json.dumps(data, indent=2)+"\n")
    print("s at theta=0:", scores[0], "=", float(scores[0]))
    print("s at theta=pi:", scores[1], "=", float(scores[1]))
    print("Largest sampled full-space KL residual:", max(r["max_kl"] for r in rows))


if __name__ == "__main__":
    main()
