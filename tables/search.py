"""Finite, reproducible searches on fixed symmetry sectors. All targets are squared norms."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import least_squares, minimize
import symmetry as sym
from pauli_families import pauli_words

KL_TOL = 2e-8
SCORE_TOL = 2e-6

@lru_cache(None)
def operators(n, family):
    return np.stack([sym.operator_word(tuple(w)) for w in pauli_words(n, family)])

def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "big")

def validate(frame, ops):
    k = frame.shape[1]
    gram = frame.conj().T @ frame
    comp = frame.conj().T @ (ops @ frame)
    coeff = comp.trace(axis1=1, axis2=2).real / k
    kl = comp - coeff[:, None, None] * np.eye(k)
    return dict(s=float(coeff @ coeff), orth=float(np.max(abs(gram-np.eye(k)))),
                kl=float(np.max(abs(kl))))

def symmetry_error(v, mode, n):
    if mode == "unconstrained":
        return 0.
    ops = [sym.cyclic_shift_matrix(n)] if mode.startswith("cyclic") else sym.adjacent_swap_generators(n)
    p = v @ v.conj().T
    if mode.endswith("basis"):
        return float(max(np.max(abs(g @ v-v)) for g in ops))
    return float(max(np.max(abs(g @ p-p @ g)) for g in ops))

@dataclass
class Block:
    copies: tuple
    rank: int

class Branch:
    def __init__(self, name, blocks):
        self.name = name
        self.blocks = [b for b in blocks if b.rank]
        self.k = sum(len(b.copies)*b.rank for b in self.blocks)
        self.dim = self.blocks[0].copies[0].shape[0]
        self._directions = None

    def expand(self, x):
        z = np.ascontiguousarray(x).view(complex)
        cols = []
        offset = 0
        for block in self.blocks:
            d = block.copies[0].shape[1]
            size = d * block.rank
            w = z[offset:offset+size].reshape(d, block.rank)
            cols.extend(b @ w for b in block.copies)
            offset += size
        return np.column_stack(cols)

    def adjoint(self, g):
        off = 0
        parts = []
        for block in self.blocks:
            total = 0
            for b in block.copies:
                total = total + b.conj().T @ g[:,off:off+block.rank]
                off += block.rank
            parts.append(total.ravel())
        return np.ascontiguousarray(np.concatenate(parts)).view(float)

    def random(self, rng):
        parts = []
        for block in self.blocks:
            shape = (block.copies[0].shape[1], block.rank)
            z = rng.normal(size=shape) + 1j*rng.normal(size=shape)
            parts.append(np.linalg.qr(z)[0].ravel())
        return np.ascontiguousarray(np.concatenate(parts)).view(float)

    def directions(self, size):
        if self._directions is None:
            self._directions = np.stack([self.expand(e) for e in np.eye(size)[::2]])
        return self._directions

def branches(case, mode):
    n, k = case.n, case.k
    if mode == "unconstrained":
        yield Branch("full", [Block((np.eye(2**n),),k)])
    elif mode.startswith("cyclic"):
        bases = sym.cyclic_sector_bases(n)[1]
        ranks = sym.enumerate_rank_allocations(k, [b.shape[1] for b in bases])
        for r in ranks:
            if mode.endswith("basis") and r[0] != k:
                continue
            yield Branch(",".join(map(str,r)), [Block((b,),a) for b,a in zip(bases,r)])
    else:
        blocks = sym.spin_blocks(n)
        for r in sym.enumerate_pi_allocations(k,blocks):
            if mode.endswith("basis") and r[0] != k:
                continue
            items = []
            for b,a in zip(blocks,r):
                copies = tuple(b.basis[:,i*b.spin_dim:(i+1)*b.spin_dim] for i in range(b.multiplicity))
                items.append(Block(copies,a))
            yield Branch(",".join(map(str,r)), items)

def residual(v, ops, target):
    k = v.shape[1]
    ev = ops @ v
    comp = v.conj().T @ ev
    alpha = comp.trace(axis1=1,axis2=2).real / k
    gram = v.conj().T @ v - np.eye(k)
    errors = comp - alpha[:,None,None] * np.eye(k)
    if target == 0:
        errors = comp
    mats = np.concatenate([gram[None],errors])
    extra = alpha @ alpha - target if target is not None and target > 0 else 0.
    return ev, alpha, mats, extra

def polish(branch, ops, x, target):
    # Newton correction on the full matrix equations, with a fresh Jacobian at each step.
    eye = np.eye(branch.k)
    d = branch.directions(len(x))
    for _ in range(10):
        v = branch.expand(x)
        ev, a, mats, delta = residual(v,ops,target)
        if np.max(abs(mats)) < 3e-11 and abs(delta) < 1e-9:
            break
        q = np.einsum("pik,eil->pekl", d.conj(), np.concatenate([v[None],ev]), optimize=True)
        h = q.swapaxes(-1,-2).conj()
        deriv = np.stack([q+h, 1j*(h-q)],axis=1).reshape(len(x),*q.shape[1:])
        da = deriv[:,1:].trace(axis1=2,axis2=3).real / branch.k
        if target != 0:
            deriv[:,1:] -= da[:,:,None,None]*eye
        jac = np.ascontiguousarray(deriv).view(float).reshape(len(x),-1).T
        rhs = np.ascontiguousarray(mats).view(float).ravel()
        if target is not None and target > 0:
            jac = np.vstack([jac,2*(da@a)])
            rhs = np.append(rhs,delta)
        dx = lstsq(jac,-rhs,cond=1e-8,lapack_driver="gelsd")[0]
        norm = rhs @ rhs
        for step in (1.,.5,.25,.125,.0625):
            newx = x + step*dx
            _,_,rm,de = residual(branch.expand(newx),ops,target)
            if np.vdot(rm,rm).real + de*de < norm:
                x = newx
                break
        else:
            break
    return x

def run_trial(branch, ops, target, seed, warm=None):
    x = branch.random(np.random.default_rng(seed)) if warm is None else warm.copy()
    def objective(z):
        v = branch.expand(z)
        ev, a, mats, delta = residual(v,ops,target)
        loss = np.vdot(mats,mats).real + delta*delta
        grad = 4*(v @ mats[0] + (ev @ mats[1:]).sum(axis=0))
        if target is not None and target > 0:
            grad += (8*delta/branch.k)*(a[:,None,None]*ev).sum(axis=0)
        return loss, branch.adjoint(grad)
    fit = minimize(objective,x,jac=True,method="L-BFGS-B",
                   options=dict(maxiter=150, ftol=1e-15,gtol=1e-11,maxcor=12))
    x = fit.x
    if fit.fun < .012 and fit.fun > 1e-21:
        x = polish(branch,ops,x,target)
    v = branch.expand(x)
    s = validate(v,ops)
    return s, v, x

def accepted(metrics,target, matrix_tol=KL_TOL, score_tol=SCORE_TOL):
    return (np.isfinite(list(metrics.values())).all() and metrics["orth"] <= matrix_tol
            and metrics["kl"] <= matrix_tol
            and (target is None or abs(metrics["s"]-target)<=score_tol))


def restore_target(branch, ops, target, x):
    """Damped least squares for a near-feasible candidate at a nonzero squared target."""
    directions = branch.directions(len(x))
    eye = np.eye(branch.k)

    def equations(z):
        _, _, matrices, delta = residual(branch.expand(z), ops, target)
        return np.append(np.ascontiguousarray(matrices).view(float).ravel(), delta)

    def jacobian(z):
        v = branch.expand(z)
        ev, alpha, _, _ = residual(v, ops, target)
        q = np.einsum("pik,eil->pekl", directions.conj(), np.concatenate([v[None],ev]), optimize=True)
        h = q.swapaxes(-1,-2).conj()
        derivative = np.stack([q+h, 1j*(h-q)],axis=1).reshape(len(z),*q.shape[1:])
        da = derivative[:,1:].trace(axis1=2,axis2=3).real / branch.k
        derivative[:,1:] -= da[:,:,None,None]*eye
        matrix = np.ascontiguousarray(derivative).view(float).reshape(len(z),-1).T
        return np.vstack([matrix, 2*(da@alpha)])

    fit = least_squares(equations, x, jac=jacobian, method="trf", max_nfev=200,
                        ftol=1e-14, xtol=1e-14, gtol=1e-14)
    return branch.expand(fit.x)
