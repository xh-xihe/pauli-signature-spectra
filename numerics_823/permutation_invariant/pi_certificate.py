"""Verify a true eight-qubit PI KL code by a rational quadratic contraction.

Unknown x_w assigns the same real amplitude to each bitstring of weight w,
with even w in logical 0 and odd w in logical 1.  Fixing the first two
qubits leaves six spectators.  Tracing them out gives the forms below.
The agreement of both logical two-qubit densities, their vanishing
logical cross reductions and one norm equation give the nine quadrics.

With rational center v and A=J(v), T(x)=x-A^{-1}f(x) has Lipschitz
constant <=2rS in the infinity-norm box of radius r about v.  Here S
bounds the absolute coefficient sum of each corrected quadratic term.
The rational inequalities below give a self-map and contraction.
"""

import numpy as np
import sympy as sy
from math import comb


def form(a, b, p, q):
    M = np.zeros((9, 9), int)
    for k in range(7):
        if (a + k) % 2 == p and (b + k) % 2 == q:
            M[k + a, k + b] += comb(6, k)
    return M


# logical density-matrix diagonal equality for the allowed 2-RDM entries, off-diagonal logical full cancellation, norm
F = [form(a, b, 0, 0) - form(a, b, 1, 1) for a, b in [(0, 0), (1, 1), (2, 2), (0, 2)]]
F += [form(a, b, 0, 1) for a, b in [(0, 1), (1, 0), (1, 2), (2, 1)]]
F += [np.diag([comb(8, i) if i % 2 == 0 else 0 for i in range(9)])]
F = np.asarray(F)
# choose rational center and derivative inverse; contraction using exact rational coefficients
v = sy.Matrix(
    [
        sy.Rational(a)
        for a in [
            "500028854230781/1000000000000000",
            "10730944006521/50000000000000",
            "8361991819367/125000000000000",
            "-76593565112749/1000000000000000",
            "36067312188553/500000000000000",
            "-8456202797621/200000000000000",
            "-24004250891759/250000000000000",
            "-159244867319989/1000000000000000",
            "-11967648065841/250000000000000",
        ]
    ]
)
H = [sy.Matrix(u) for u in F]


def residual_and_inverse(center):
    derivative = sy.Matrix.vstack(*[center.T * (h + h.T) for h in H])
    residual = sy.Matrix(
        [(center.T * h * center)[0] - int(i == 8) for i, h in enumerate(H)]
    )
    return residual, derivative.inv()


# Take one rational Newton step, then use a decimal rational center.
# The subsequent contraction test verifies the new box independently.
y, inv = residual_and_inverse(v)
denominator = 10**31
v = (v - inv * y).applyfunc(lambda t: sy.floor(t * denominator) / denominator)
y, inv = residual_and_inverse(v)
r = sy.Rational(1, 10**26)
Q = [sum([inv[i, k] * H[k] for k in range(9)], sy.zeros(9)) for i in range(9)]
S = max(sum(abs(t) for t in h) for h in Q)
eta = max(abs(t) for t in inv * y)
lip = 2 * r * S
print(
    "Newton defect",
    float(eta),
    "r",
    float(r),
    "curvature",
    float(S),
    "Lipschitz constant",
    float(lip),
)
assert eta + r * r * S < r and lip < 1
# exact objective and rigorous enclosure, for computationally normalized reps at given center, using diagonal logical t=0 only
paul = [
    sy.eye(2),
    sy.Matrix([[0, 1], [1, 0]]),
    sy.Matrix([[0, -sy.I], [sy.I, 0]]),
    sy.diag(1, -1),
]
sc = sy.S.Zero
err = sy.S.Zero
for i in range(1, 4):
    for j in range(4):
        E = sy.kronecker_product(paul[i], paul[j])
        wgt = 8 if j == 0 else 28
        h = sum(
            [
                E[l, k] * sy.Matrix(form(k.bit_count(), l.bit_count(), 0, 0))
                for k in range(4)
                for l in range(4)
            ],
            sy.zeros(9),
        )
        h = sy.re((h + h.T) / 2)
        y = (v.T * h * v)[0]
        dq = r * sum(abs(z) for z in 2 * h * v) + r * r * sum(abs(z) for z in h)
        sc += wgt * y * y
        err += wgt * (2 * abs(y) * dq + dq * dq)
print("exact code objective in", float(sc - err), float(sc + err))
lower = sy.floor((sc - err) * 10**14) / 10**14
upper = sy.ceiling((sc + err) * 10**14) / 10**14
assert 0 < upper - lower <= sy.Rational(2, 10**14)
print("Certified squared signature lies in", lower, "to", upper)
print("Decimal enclosure:", sy.N(lower, 16), "to", sy.N(upper, 16))
