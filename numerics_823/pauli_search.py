"""Unrestricted Grassmannian search for rank-two multiqubit distance-three codes."""

from itertools import combinations, product

import numpy as np
from numba import njit
from scipy.optimize import minimize


def pauli_actions(n=8):
    states = np.arange(2**n)
    partners, phases = [], []
    for weight in (1, 2):
        for sites in combinations(range(n), weight):
            for letters in product("XYZ", repeat=weight):
                x = sum(1 << i for i, p in zip(sites, letters) if p in "XY")
                z = sum(1 << i for i, p in zip(sites, letters) if p in "ZY")
                source = states ^ x
                partners.append(source)
                phases.append(
                    [
                        (1j ** (x & z).bit_count()) * ((-1) ** (int(q) & z).bit_count())
                        for q in source
                    ]
                )
    return np.array(partners, dtype=np.int32), np.array(phases)


@njit(nogil=True)
def residual_loss(frame, partners, phases, target, target_weight):
    # frame stores the two codewords as rows. Pauli labels use low-bit-first sites.
    m, dim = partners.shape
    compressions = np.empty((m, 4))
    work0 = np.empty(dim, np.complex128)
    work1 = np.empty(dim, np.complex128)
    squared_signature = 0.0
    kl_loss = 0.0
    for j in range(m):
        norm0 = norm1 = 0.0
        overlap = 0j
        for i in range(dim):
            src, factor = partners[j, i], phases[j, i]
            u, v = factor * frame[0, src], factor * frame[1, src]
            norm0 += (frame[0, i].conjugate() * u).real
            norm1 += (frame[1, i].conjugate() * v).real
            overlap += frame[0, i].conjugate() * v
        mean, diff = (norm0 + norm1) / 2, (norm0 - norm1) / 2
        compressions[j] = (mean, diff, overlap.real, overlap.imag)
        squared_signature += mean * mean
        kl_loss += diff * diff + overlap.real**2 + overlap.imag**2
    gap = squared_signature - target
    gradient = np.zeros_like(frame)
    for j in range(m):
        mean, diff, re, im = compressions[j]
        weight = mean * target_weight if target == 0 else 2 * mean * gap * target_weight
        for i in range(dim):
            src, factor = partners[j, i], phases[j, i]
            work0[i] = factor * frame[0, src]
            work1[i] = factor * frame[1, src]
        gradient[0] += (weight + diff) * work0 + (re - 1j * im) * work1
        gradient[1] += (weight - diff) * work1 + (re + 1j * im) * work0
    # At the pure endpoint solve the individual signature equations directly.
    target_loss = squared_signature if target == 0 else gap**2
    return (kl_loss + target_weight * target_loss) / 2, gradient


def polar(raw):
    values, vectors = np.linalg.eigh(raw.conj().T @ raw)
    if values[0] < 1e-14:
        raise ValueError("trial frame lost rank")
    inverse_root = (vectors / np.sqrt(values)) @ vectors.conj().T
    return raw @ inverse_root, inverse_root


def search(frame, actions, target, weight=0.05, maxiter=500):
    """Minimize the traceless KL residual plus a squared target penalty."""

    dim = len(frame)

    def objective(flat):
        raw = flat.view(np.complex128).reshape(2, dim).T
        view, inv = polar(raw)
        loss, gradient = residual_loss(
            np.ascontiguousarray(view.T), *actions, target, weight
        )
        # The objective is invariant under a change of logical basis, so only
        # the horizontal component of the derivative of the polar frame contributes.
        grad = gradient.T
        grad = (grad - view @ (view.conj().T @ grad)) @ inv
        return loss, np.ascontiguousarray(grad.T).ravel().view(float)

    initial = np.ascontiguousarray(frame.T).ravel().view(float)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": maxiter,
            "maxcor": 14,
            "gtol": 5e-13,
            "ftol": 1e-25,
            "maxls": 45,
        },
    )
    frame, _ = polar(result.x.view(np.complex128).reshape(2, dim).T)
    return frame, result.nit, result.nfev


def verify(frame):
    """Independent check from partial traces and 2x2 or 4x4 dense Pauli matrices."""
    single = [
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1.0, -1.0]),
    ]
    a = [0.0, 0.0]
    max_kl = 0.0
    eye = np.eye(2)
    n = len(frame).bit_length() - 1
    tensors = frame.reshape((2,) * n + (2,))
    for weight in (1, 2):
        observables = (
            single if weight == 1 else [np.kron(p, q) for p in single for q in single]
        )
        obs = np.asarray(observables)
        for sites in combinations(range(n), weight):
            axes = tuple(n - 1 - i for i in sites)
            ordered = np.moveaxis(tensors, axes, range(weight)).reshape(
                2**weight, -1, 2
            )
            rdm = np.einsum("aui,buj->ijab", ordered.conj(), ordered)
            gram = np.einsum("pab,ijab->pij", obs, rdm)
            mean = gram.trace(axis1=1, axis2=2).real / 2
            max_kl = max(
                max_kl, np.max(np.abs(gram - mean[:, None, None] * eye)).item()
            )
            a[weight - 1] += np.dot(mean, mean).item()
    return {
        "A1": a[0],
        "A2": a[1],
        "s": sum(a),
        "lambda": np.sqrt(sum(a)).item(),
        "max_kl": max_kl,
        "orthogonality": np.max(np.abs(frame.conj().T @ frame - eye)).item(),
    }


def correct(frame, actions, target=None, steps=12, tolerance=3e-12):
    """Restore the KL equations by damped Gauss–Newton steps on horizontal tangents."""
    from scipy.linalg import cho_factor, cho_solve

    partners, phases = actions
    frame = polar(frame)[0]
    m = len(partners)

    def data(view):
        acted = phases[:, :, None] * view[partners]
        gram = view.conj().T @ acted
        mean = gram.trace(axis1=1, axis2=2).real / 2
        res = np.r_[
            (gram[:, 0, 0].real - gram[:, 1, 1].real) / 2,
            gram[:, 0, 1].real,
            gram[:, 0, 1].imag,
        ]
        if target == 0:
            res = np.r_[res, mean]
        elif target is not None:
            res = np.r_[res, mean @ mean - target]
        return res, acted, mean

    for _ in range(steps):
        res, acted, mean = data(frame)
        if np.max(np.abs(res)) < tolerance:
            break
        rows = np.empty((len(res), len(frame), 2), dtype=complex)
        rows[:m] = acted
        rows[:m, :, 1] *= -1
        rows[m : 2 * m] = acted[:, :, ::-1]
        rows[2 * m : 3 * m] = acted[:, :, ::-1] * np.array([-1j, 1j])
        if target == 0:
            rows[3 * m :] = acted
        elif target is not None:
            rows[-1] = np.einsum("m,mdi->di", 2 * mean, acted)
        rows -= frame @ (frame.conj().T @ rows)
        jac = np.ascontiguousarray(rows).view(float).reshape(len(res), -1)
        system = jac @ jac.T
        system.flat[:: len(res) + 1] += max(2e-13, 1e-4 * np.max(np.abs(res)))
        dual = cho_solve(
            cho_factor(system, check_finite=False), -res, check_finite=False
        )
        direction = (dual @ jac).view(complex).reshape(frame.shape)
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            trial = polar(frame + scale * direction)[0]
            if np.linalg.norm(data(trial)[0]) < np.linalg.norm(res):
                frame = trial
                break
        else:
            break
    return frame
