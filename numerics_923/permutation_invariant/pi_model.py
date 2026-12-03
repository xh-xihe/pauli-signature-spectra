"""Dicke-basis KL residuals, analytic Jacobian, and full-Pauli verification."""

import numpy as np
from math import sqrt, comb

n = 9
I = np.eye(n + 1)
B = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
jplus = np.diag(np.sqrt(np.arange(1, n + 1) * np.arange(n, 0, -1)), 1)
J = np.array(
    [jplus + jplus.T, -1j * (jplus - jplus.T), np.diag(n - 2 * np.arange(n + 1))]
)
ab = [(0, 0), (1, 1), (0, 1), (0, 2), (1, 2), (2, 2)]
H = np.array(
    [I]
    + list(J / n)
    + [
        ((J[a] @ J[b] + J[b] @ J[a]) / 2 - (I * n if a == b else 0)) / (n * (n - 1))
        for a, b in ab
    ]
)
weights = np.array([0] + [n] * 3 + [comb(n, 2) * (1 if a == b else 2) for a, b in ab])


def pack(x):
    return np.concatenate([x.real.flatten(), x.imag.flatten()])


def unpack(v):
    a, b = np.split(v, 2)
    return (a + 1j * b).reshape(n + 1, 2)


def pack_batch(x):
    return np.concatenate(
        [x.real.reshape(len(x), -1), x.imag.reshape(len(x), -1)], axis=1
    )


class Eval:
    def __init__(self):
        self.x = None

    def calc(self, x):
        if self.x is not None and np.array_equal(x, self.x):
            return
        self.x = x.copy()
        X = unpack(x)
        hx = H @ X
        G = X.conj().T @ hx
        F = (np.einsum("hab,pba->hp", G, B) * 0.5).real
        a = F[:, 0]
        F[0, 0] -= 1
        self.con = np.r_[F[0, 0], F[:-1, 1:].flatten()]
        j = hx[:, None, :, :] @ B
        self.jac = pack_batch(
            np.concatenate([j[:1, 0], j[:-1, 1:].reshape(-1, n + 1, 2)])
        )
        self.obj = (weights * a * a).sum()
        self.grad = pack(np.einsum("h,hij->ij", 2 * weights * a, hx))

    def f(self, x):
        self.calc(x)
        return -self.obj

    def j(self, x):
        self.calc(x)
        return -self.grad

    def co(self, x):
        self.calc(x)
        return self.con

    def cj(self, x):
        self.calc(x)
        return self.jac


def full_check(C):
    from itertools import combinations, product

    Hfull = np.zeros((2**n, 2), complex)
    for i in range(2**n):
        wt = i.bit_count()
        Hfull[i] = C[wt] / sqrt(comb(n, wt))
    A = [0.0, 0.0, 0.0]
    err = np.max(abs(Hfull.conj().T @ Hfull - np.eye(2)))
    ix = np.arange(2**n)
    for w in [1, 2]:
        for pos in combinations(range(n), w):
            for ps in product(range(3), repeat=w):
                mask = sum(1 << p for p, k in zip(pos, ps) if k != 2)
                phase = np.ones(2**n, complex)
                for p, k in zip(pos, ps):
                    if k == 1:
                        phase *= 1j * (1 - 2 * ((ix >> p) & 1))
                    elif k == 2:
                        phase *= 1 - 2 * ((ix >> p) & 1)
                G = Hfull[ix ^ mask].conj().T @ (phase[:, None] * Hfull)
                a = G.trace().real / 2
                err = max(err, np.max(abs(G - a * np.eye(2))))
                A[w] += a * a
    return Hfull, A, err
