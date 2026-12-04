#!/usr/bin/env python3
"""Exact ((5,3)) codes detecting E^asym_{5,2} = {X_i, Y_i, Z_i} u {Z_i Z_j} with nonzero signature.

Qubits 1,2 form one pair, qubits 3,4 a second pair, qubit 5 is single.  With the Bell states
    Phi+- = (|00> +- |11>)/sqrt2 ,   Psi+- = (|01> +- |10>)/sqrt2
and angles xi, eta, theta, phi related by
    cos 2theta =  cos(2 xi)/3 ,      cos 2phi = -cos(2 eta)/3 ,
put, on the pair (1,2),
    mu  = cos(theta) Phi- + sin(theta) Psi+ ,   nu = sin(theta) Phi- - cos(theta) Psi+ ,
    chi = cos(xi)   Psi- + sin(xi)   Phi+ ,
and, on the pair (3,4),
    rho+- = cos(eta) Phi+- + sin(eta) Psi-+ ,   tau+- = cos(phi) Phi+- + sin(phi) Psi-+ ,
    kappa+- = sin(phi) Phi+- - cos(phi) Psi-+ .
The code is spanned by
    c1 = ( mu rho+ |0> + chi tau+ |1> ) / sqrt2
    c2 = ( mu rho- |1> - chi tau- |0> ) / sqrt2
    c3 =   nu ( kappa- |0> + kappa+ |1> ) / sqrt2 .
Claim: c1, c2, c3 are orthonormal, every one of the 25 operators compresses to a scalar, and the
only non-zero scalars are
    alpha(Z1 Z2) = -cos(2 xi)/3 ,   alpha(Z3 Z4) = cos(2 eta)/3 ,
so  lambda*^2 = (cos^2 2xi + cos^2 2eta)/9  takes every value in [0, 2/9].

This script checks the claim three ways:
  (1) symbolically for all xi, eta (polynomial identities modulo the trigonometric relations),
  (2) in exact arithmetic at xi = eta = 0 (lambda*^2 = 2/9), printing the codewords,
  (3) numerically on a grid of (xi, eta).
Requires numpy and sympy.  Run:  python3 verify_asym52_K3_family.py   (about one second)
See note_asym52_K3_interval.tex for the statement and a proof by hand.
"""
import numpy as np
import sympy as sp

N = 5
PAULI_NP = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def family_strings():
    out = []
    for i in range(N):
        for p in "XYZ":
            out.append("I" * i + p + "I" * (N - 1 - i))
    for i in range(N):
        for j in range(i + 1, N):
            s = ["I"] * N
            s[i] = s[j] = "Z"
            out.append("".join(s))
    return out


def pauli_np(s):
    m = np.array([[1.0 + 0j]])
    for ch in s:
        m = np.kron(m, PAULI_NP[ch])
    return m


def kron_list(vs, kron):
    out = vs[0]
    for v in vs[1:]:
        out = kron(out, v)
    return out


def codewords(ct, st, cx, sx, cp, sp_, ce, se, vec, kron):
    """Return the three codewords multiplied by 2*sqrt(2) (the Bell vectors are left unnormalised).

    vec(list) builds a column vector, kron the Kronecker product, in the caller's arithmetic."""
    # unnormalised Bell vectors (norm^2 = 2) in the order |00>,|01>,|10>,|11>
    Php, Phm = vec([1, 0, 0, 1]), vec([1, 0, 0, -1])
    Psp, Psm = vec([0, 1, 1, 0]), vec([0, 1, -1, 0])
    k0, k1 = vec([1, 0]), vec([0, 1])
    mu = ct * Phm + st * Psp
    nu = st * Phm - ct * Psp
    chi = cx * Psm + sx * Php
    rho_p, rho_m = ce * Php + se * Psm, ce * Phm + se * Psp
    tau_p, tau_m = cp * Php + sp_ * Psm, cp * Phm + sp_ * Psp
    kap_p, kap_m = sp_ * Php - cp * Psm, sp_ * Phm - cp * Psp
    c1 = kron_list([mu, rho_p, k0], kron) + kron_list([chi, tau_p, k1], kron)
    c2 = kron_list([mu, rho_m, k1], kron) - kron_list([chi, tau_m, k0], kron)
    c3 = kron_list([nu, kap_m, k0], kron) + kron_list([nu, kap_p, k1], kron)
    return c1, c2, c3          # each has squared norm 2 * 2 * 2 = 8 when the angles are consistent


# ----------------------------------------------------------------------------------------------
def symbolic_check():
    ct, st, cx, sx, cp, sp_, ce, se = sp.symbols("ct st cx sx cp sp ce se", real=True)
    gens = (ct, st, cx, sx, cp, sp_, ce, se)
    relations = [
        ct**2 + st**2 - 1, cx**2 + sx**2 - 1, cp**2 + sp_**2 - 1, ce**2 + se**2 - 1,
        3 * (ct**2 - st**2) - (cx**2 - sx**2),          # cos 2theta = cos(2 xi)/3
        3 * (cp**2 - sp_**2) + (ce**2 - se**2),         # cos 2phi  = -cos(2 eta)/3
    ]
    G = sp.groebner(relations, *gens, order="grevlex", domain=sp.QQ)
    vec = lambda l: sp.Matrix(l)
    kron = lambda a, b: sp.Matrix(sp.kronecker_product(a, b))
    c = codewords(ct, st, cx, sx, cp, sp_, ce, se, vec, kron)
    V = sp.Matrix.hstack(*c)                                   # 32 x 3, real polynomial entries
    gram = (V.T * V).applyfunc(sp.expand) - 8 * sp.eye(3)
    for e in gram:
        assert G.reduce(e)[1] == 0, "orthonormality fails"
    alpha = {s: sp.Integer(0) for s in family_strings()}
    alpha["ZZIII"] = -(cx**2 - sx**2) / 3
    alpha["IIZZI"] = (ce**2 - se**2) / 3
    for s in family_strings():
        E = sp.Matrix(pauli_np(s).real.astype(int)) + sp.I * sp.Matrix(pauli_np(s).imag.astype(int))
        M = (V.T * E * V).applyfunc(sp.expand) - 8 * alpha[s] * sp.eye(3)
        for e in M:
            re_, im_ = sp.re(e), sp.im(e)
            assert G.reduce(sp.expand(re_))[1] == 0 and G.reduce(sp.expand(im_))[1] == 0, "KL fails for " + s
    print("(1) symbolic check passed: orthonormality and all 25 Knill-Laflamme conditions hold")
    print("    identically in (xi, eta), with alpha(Z1Z2) = -cos(2xi)/3, alpha(Z3Z4) = cos(2eta)/3, others 0.")


# ----------------------------------------------------------------------------------------------
def exact_endpoint():
    r2, r3 = sp.sqrt(2), sp.sqrt(3)
    # xi = eta = 0:  cos^2 theta = 2/3, cos^2 phi = 1/3
    ct, st, cx, sx = r2 / r3, 1 / r3, sp.Integer(1), sp.Integer(0)
    cp, sp_, ce, se = 1 / r3, r2 / r3, sp.Integer(1), sp.Integer(0)
    vec = lambda l: sp.Matrix(l)
    kron = lambda a, b: sp.Matrix(sp.kronecker_product(a, b))
    c = codewords(ct, st, cx, sx, cp, sp_, ce, se, vec, kron)
    V = sp.Matrix.hstack(*c) / sp.sqrt(8)
    assert (V.T * V).applyfunc(sp.simplify) == sp.eye(3)
    total = sp.Integer(0)
    nonzero = {}
    for s in family_strings():
        E = sp.Matrix(pauli_np(s).real.astype(int)) + sp.I * sp.Matrix(pauli_np(s).imag.astype(int))
        M = (V.T * E * V).applyfunc(sp.simplify)
        a = sp.simplify(M.trace() / 3)
        assert (M - a * sp.eye(3)).applyfunc(sp.simplify) == sp.zeros(3, 3), "KL fails for " + s
        total += a**2
        if a != 0:
            nonzero[s] = a
    print("(2) exact check at xi = eta = 0 passed.  Non-zero coefficients:", nonzero)
    print("    lambda*^2 =", sp.nsimplify(total), "  lambda* =", sp.sqrt(total), "=", sp.N(sp.sqrt(total), 12))
    print("    codewords (amplitudes times sqrt(24), sqrt(24), sqrt(72); basis |x1 x2 x3 x4 x5>):")
    scale = [sp.sqrt(24), sp.sqrt(24), sp.sqrt(72)]
    for k in range(3):
        terms = []
        for idx in range(32):
            a = sp.simplify(V[idx, k] * scale[k])
            if a != 0:
                terms.append("(%s)|%s>" % (a, format(idx, "05b")))
        print("    c%d: %s" % (k + 1, " + ".join(terms)))
    return np.array(V.evalf(30).tolist(), dtype=complex)


# ----------------------------------------------------------------------------------------------
def numeric_family(xi, eta):
    th = 0.5 * np.arccos(np.cos(2 * xi) / 3)
    ph = 0.5 * np.arccos(-np.cos(2 * eta) / 3)
    vec = lambda l: np.array(l, dtype=float)
    c = codewords(np.cos(th), np.sin(th), np.cos(xi), np.sin(xi), np.cos(ph), np.sin(ph),
                  np.cos(eta), np.sin(eta), vec, np.kron)
    return np.stack(c, axis=1) / np.sqrt(8)


def numeric_grid():
    worst_orth = worst_kl = worst_formula = 0.0
    ops = {s: pauli_np(s) for s in family_strings()}
    smin, smax = 9.0, -1.0
    for xi in np.linspace(0, np.pi / 2, 13):
        for eta in np.linspace(0, np.pi / 2, 13):
            V = numeric_family(xi, eta)
            worst_orth = max(worst_orth, np.max(abs(V.conj().T @ V - np.eye(3))))
            s = 0.0
            for name, E in ops.items():
                M = V.conj().T @ E @ V
                a = np.trace(M).real / 3
                worst_kl = max(worst_kl, np.max(abs(M - a * np.eye(3))))
                s += a * a
            worst_formula = max(worst_formula, abs(s - (np.cos(2 * xi) ** 2 + np.cos(2 * eta) ** 2) / 9))
            smin, smax = min(smin, s), max(smax, s)
    print("(3) numerical grid (13 x 13 values of xi, eta in [0, pi/2]):")
    print("    max orthonormality error %.1e, max Knill-Laflamme residual %.1e," % (worst_orth, worst_kl))
    print("    max |lambda*^2 - (cos^2 2xi + cos^2 2eta)/9| = %.1e, range of lambda*^2 on the grid [%.6f, %.6f]" % (
        worst_formula, smin, smax))


if __name__ == "__main__":
    symbolic_check()
    exact_endpoint()
    numeric_grid()
