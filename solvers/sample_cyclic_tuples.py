#!/usr/bin/env python3
"""Sample Pauli tuples and search for three-qubit codes in the cyclic +1 eigenspace."""
from __future__ import annotations

import argparse, itertools, json, random, time, math
from collections import Counter
from typing import Any

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def one_qubit_paulis() -> dict[str, np.ndarray]:
    I = np.array([[1, 0], [0, 1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {"I": I, "X": X, "Y": Y, "Z": Z}


def hermitian_pauli_basis(n: int = 3) -> tuple[list[str], np.ndarray]:
    p1 = one_qubit_paulis()
    labels, mats = [], []
    for word in itertools.product("IXYZ", repeat=n):
        label = ''.join(word)
        if label == 'I' * n:
            continue
        M = p1[word[0]]
        for ch in word[1:]:
            M = np.kron(M, p1[ch])
        labels.append(label)
        mats.append(M)
    return labels, np.stack(mats)


def cyclic_plus1_basis_n3() -> np.ndarray:
    e = np.eye(8, dtype=complex)
    b000 = e[:, 0]
    b111 = e[:, 7]
    bW1 = (e[:, 1] + e[:, 2] + e[:, 4]) / np.sqrt(3)
    bW2 = (e[:, 3] + e[:, 5] + e[:, 6]) / np.sqrt(3)
    B = np.stack([b000, bW1, bW2, b111], axis=1)
    return B


def reduced_errors_full() -> tuple[list[str], torch.Tensor]:
    labels, mats = hermitian_pauli_basis(3)
    B = cyclic_plus1_basis_n3()
    red = np.stack([B.conj().T @ M @ B for M in mats])
    return labels, torch.tensor(red, dtype=torch.complex128)


def polar_stiefel(theta: torch.Tensor) -> torch.Tensor:
    gram = theta.conj().T @ theta
    evals, evecs = torch.linalg.eigh(gram)
    evals = torch.clamp(evals.real, min=1e-12)
    invsqrt = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.conj().T
    return theta @ invsqrt


def kl_and_lambda2(theta: torch.Tensor, errors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    psi = polar_stiefel(theta)
    K = psi.shape[1]
    eye_k = torch.eye(K, dtype=torch.complex128, device=psi.device)
    comps = torch.einsum('dk,adf,fl->akl', psi.conj(), errors, psi)
    alphas = torch.real(torch.diagonal(comps, dim1=-2, dim2=-1).sum(-1)) / K
    diff = comps - alphas[:, None, None] * eye_k
    kl = torch.sum(torch.abs(diff) ** 2).real
    lam2 = torch.sum(alphas ** 2)
    return kl, lam2, alphas


def optimize_lbfgs(
    errors: torch.Tensor,
    K: int,
    mode: str,
    target: float | None = None,
    restarts: int = 8,
    iters: int = 100,
    mu: float = 800.0,
    seed: int = 0,
    init_thetas: list[torch.Tensor | None] | None = None,
    optimizer: dict | None = None,
) -> dict[str, Any]:
    optimizer = optimizer or {}
    gram_tolerance = optimizer.get("gram_tolerance")
    torch.manual_seed(seed)
    D = errors.shape[-1]
    best: dict[str, Any] | None = None
    for r in range(restarts):
        if init_thetas is not None and r < len(init_thetas) and init_thetas[r] is not None:
            theta = init_thetas[r].clone().detach()
        else:
            theta = (torch.randn(D, K) + 1j * torch.randn(D, K)).to(torch.complex128)
        theta.requires_grad_(True)
        opt = torch.optim.LBFGS(
            [theta],
            lr=optimizer.get("lr", 0.8),
            max_iter=iters,
            tolerance_grad=optimizer.get("tolerance_grad", 1e-12),
            tolerance_change=optimizer.get("tolerance_change", 1e-12),
            history_size=optimizer.get("history_size", 50),
            line_search_fn='strong_wolfe',
        )
        def closure() -> torch.Tensor:
            opt.zero_grad()
            kl, lam2, _ = kl_and_lambda2(theta, errors)
            if mode == 'feas':
                loss = kl
            elif mode == 'min':
                loss = mu * kl + lam2
            elif mode == 'max':
                loss = mu * kl - lam2
            elif mode == 'target':
                if target is None:
                    raise ValueError('target mode requires target')
                loss = mu * kl + (lam2 - target) ** 2
            else:
                raise ValueError(mode)
            loss.backward()
            return loss
        try:
            opt.step(closure)
        except Exception:
            pass
        with torch.no_grad():
            if gram_tolerance is not None:
                if not torch.isfinite(theta).all():
                    continue
                try:
                    frame = polar_stiefel(theta)
                except torch.linalg.LinAlgError:
                    continue
                gram_error = torch.linalg.matrix_norm(
                    frame.conj().T @ frame - torch.eye(K, dtype=frame.dtype, device=frame.device)
                )
                if not torch.isfinite(gram_error) or gram_error > gram_tolerance:
                    continue
            kl, lam2, alphas = kl_and_lambda2(theta, errors)
            if mode == 'feas':
                loss = kl
            elif mode == 'min':
                loss = mu * kl + lam2
            elif mode == 'max':
                loss = mu * kl - lam2
            else:
                assert target is not None
                loss = mu * kl + (lam2 - target) ** 2
            cand = {
                'loss': float(loss),
                'kl': float(kl),
                'lam2': float(lam2),
                'alphas': [float(x) for x in alphas.detach().cpu().numpy()],
                'theta': theta.detach().clone(),
            }
            if best is None or cand['loss'] < best['loss']:
                best = cand
    if best is None:
        raise RuntimeError("Every restart ended without a valid orthonormal frame")
    return best


def _stage(protocol, name, restarts, iterations):
    restarts, iterations = protocol.get("stages", {}).get(name, (restarts, iterations))
    return dict(restarts=restarts, iters=iterations, optimizer=protocol.get("optimizer"))


def feasibility_only(errors: torch.Tensor, K: int, seed: int, tol_kl: float, protocol: dict | None = None) -> dict[str, Any]:
    protocol = protocol or {}
    feas = optimize_lbfgs(errors, K, mode='feas', **_stage(protocol, "feasibility", 12, 110), seed=seed)
    if feas['kl'] <= tol_kl:
        return {'feasible': True, 'feas_kl': feas['kl'], 'theta': feas['theta']}
    # harden if near-feasible or to confirm infeasibility
    if feas['kl'] < 0.2:
        feas2 = optimize_lbfgs(errors, K, mode='feas', **_stage(protocol, "feasibility_retry_near", 36, 180), seed=seed+17, init_thetas=[feas['theta']])
    else:
        feas2 = optimize_lbfgs(errors, K, mode='feas', **_stage(protocol, "feasibility_retry_far", 24, 150), seed=seed+17, init_thetas=[feas['theta']])
    best = feas2 if feas2['kl'] < feas['kl'] else feas
    return {'feasible': best['kl'] <= tol_kl, 'feas_kl': best['kl'], 'theta': best['theta']}


def endpoint_and_scan(errors: torch.Tensor, K: int, seed: int, theta0: torch.Tensor, tol_kl: float, grid_points: int, dense: bool = False, protocol: dict | None = None) -> dict[str, Any]:
    protocol = protocol or {}
    mu = protocol.get("kl_weight", 1000.0)
    bestmin = optimize_lbfgs(errors, K, mode='min', **_stage(protocol, "endpoint", 12, 140), mu=mu, seed=seed+101, init_thetas=[theta0])
    bestmax = optimize_lbfgs(errors, K, mode='max', **_stage(protocol, "endpoint", 12, 140), mu=mu, seed=seed+201, init_thetas=[theta0])
    if bestmin['kl'] > tol_kl:
        bestmin = optimize_lbfgs(errors, K, mode='min', **_stage(protocol, "endpoint_retry", 24, 200), mu=2*mu, seed=seed+111, init_thetas=[bestmin['theta'], theta0])
    if bestmax['kl'] > tol_kl:
        bestmax = optimize_lbfgs(errors, K, mode='max', **_stage(protocol, "endpoint_retry", 24, 200), mu=2*mu, seed=seed+211, init_thetas=[bestmax['theta'], theta0])
    lam_min = float(bestmin['lam2']); lam_max = float(bestmax['lam2'])
    if lam_min > lam_max:
        lam_min, lam_max = lam_max, lam_min
        bestmin, bestmax = bestmax, bestmin
    width = lam_max - lam_min
    scans: list[dict[str, Any]] = []
    if width < 1e-10:
        return {
            'lam_min': lam_min,
            'lam_max': lam_max,
            'bestmin_kl': float(bestmin['kl']),
            'bestmax_kl': float(bestmax['kl']),
            'all_ok': True,
            'scans': scans,
        }
    npts = 21 if dense else grid_points
    targets = np.linspace(lam_min, lam_max, npts)
    target_tol = max(2e-3, 0.01 * max(1.0, width))
    warm = [bestmin['theta'], bestmax['theta'], theta0]
    for i, t in enumerate(targets):
        best = optimize_lbfgs(errors, K, mode='target', target=float(t), **_stage(protocol, "target", 6 if not dense else 10, 120 if not dense else 160), mu=mu, seed=seed+300+i, init_thetas=warm)
        ok = best['kl'] < tol_kl and abs(best['lam2'] - t) < target_tol
        if not ok:
            best = optimize_lbfgs(errors, K, mode='target', target=float(t), **_stage(protocol, "target_retry", 18 if not dense else 24, 200 if not dense else 240), mu=1.5*mu, seed=seed+600+i, init_thetas=[best['theta']] + warm)
            ok = best['kl'] < tol_kl and abs(best['lam2'] - t) < target_tol
        scans.append({'target': float(t), 'lam2': float(best['lam2']), 'kl': float(best['kl']), 'ok': bool(ok)})
        if ok:
            warm = [best['theta'], warm[0], warm[1]]
    return {
        'lam_min': lam_min,
        'lam_max': lam_max,
        'bestmin_kl': float(bestmin['kl']),
        'bestmax_kl': float(bestmax['kl']),
        'all_ok': bool(all(s['ok'] for s in scans)),
        'scans': scans,
    }


def categorize(x: float) -> str:
    # helpful exact-looking categories
    specials = [0, 1/7, 2/7, 3/7, 4/7, 5/7, 6/7, 1, 8/7, 9/7, 10/7, 11/7, 12/7, 13/7, 2, 3]
    for v in specials:
        if abs(x - v) < 5e-3:
            # pretty print rationals with denominator 7 when relevant
            if abs(v-round(v))<1e-12:
                return str(int(round(v)))
            num = round(v*7)
            return f"{num}/7"
    return f"{x:.4f}"


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {'total_sets': len(records)}
    by_size: dict[str, Any] = {}
    for m in sorted({r['m'] for r in records}):
        subset = [r for r in records if r['m'] == m]
        feas = [r for r in subset if r['result']['feasible']]
        pos = [r for r in feas if r['result'].get('lam_max', 0.0) - r['result'].get('lam_min', 0.0) > 1e-3]
        by_size[str(m)] = {
            'total_sets': len(subset),
            'feasible_sets': len(feas),
            'infeasible_sets': len(subset) - len(feas),
            'interval_consistent_sets': sum(1 for r in feas if r['result'].get('all_ok', False)),
            'positive_width_sets': len(pos),
            'lam_min_categories': dict(Counter(categorize(r['result'].get('lam_min', 0.0)) for r in feas)),
            'lam_max_categories': dict(Counter(categorize(r['result'].get('lam_max', 0.0)) for r in feas)),
        }
    out['by_size'] = by_size
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', type=int, nargs='+', default=[6,5])
    parser.add_argument('--sets-per-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=314159)
    parser.add_argument('--grid-points', type=int, default=9)
    parser.add_argument('--tol-kl', type=float, default=1e-7)
    parser.add_argument('--output', type=str, default='sample_cyclic_tuples_results.json')
    parser.add_argument('--dense-rechecks', action='store_true')
    args = parser.parse_args()

    labels, red = reduced_errors_full()
    rng = random.Random(args.seed)
    t0 = time.time()
    records: list[dict[str, Any]] = []

    for m in args.sizes:
        for s in range(args.sets_per_size):
            idx = rng.sample(range(len(labels)), m)
            errors = red[idx]
            feas = feasibility_only(errors, 2, seed=args.seed*1000 + 100*m + s, tol_kl=args.tol_kl)
            if not feas['feasible']:
                rec = {'m': m, 'set_id': s, 'indices': idx, 'labels': [labels[i] for i in idx], 'result': {'feasible': False, 'feas_kl': float(feas['feas_kl'])}}
                records.append(rec)
                print(f"m={m:2d} set={s:2d} infeasible bestKL={feas['feas_kl']:.6g}")
                continue
            detail = endpoint_and_scan(errors, 2, seed=args.seed*1000 + 100*m + s, theta0=feas['theta'], tol_kl=args.tol_kl, grid_points=args.grid_points, dense=False)
            result = {'feasible': True, 'feas_kl': float(feas['feas_kl']), **detail}
            rec = {'m': m, 'set_id': s, 'indices': idx, 'labels': [labels[i] for i in idx], 'result': result}
            records.append(rec)
            print(f"m={m:2d} set={s:2d} feasible lam2=[{result['lam_min']:.6g},{result['lam_max']:.6g}] ok={result['all_ok']}")

    # choose a few representative positive-width examples for denser scans
    if args.dense_rechecks:
        representatives: list[int] = []
        # one near max 1, one near 9/7, one near 13/7 if available, and one tiny near 0-1e-3 if available
        criteria = [
            lambda r: r['result']['feasible'] and r['result']['lam_max'] > 0.95 and r['result']['lam_max'] < 1.05 and (r['result']['lam_max'] - r['result']['lam_min']) > 1e-3,
            lambda r: r['result']['feasible'] and r['result']['lam_max'] > 1.2 and r['result']['lam_max'] < 1.35,
            lambda r: r['result']['feasible'] and r['result']['lam_max'] > 1.75 and r['result']['lam_max'] < 1.95,
            lambda r: r['result']['feasible'] and r['result']['lam_max'] > 1e-3 and r['result']['lam_max'] < 0.05,
        ]
        for crit in criteria:
            for i, rec in enumerate(records):
                if crit(rec):
                    representatives.append(i)
                    break
        representatives = sorted(set(representatives))
        for i in representatives:
            rec = records[i]
            errors = red[rec['indices']]
            theta0 = feasibility_only(errors, 2, seed=args.seed*1000 + 7000 + i, tol_kl=args.tol_kl)['theta']
            dense = endpoint_and_scan(errors, 2, seed=args.seed*1000 + 8000 + i, theta0=theta0, tol_kl=args.tol_kl, grid_points=args.grid_points, dense=True)
            rec['dense_recheck'] = dense
            print(f"dense recheck on m={rec['m']} set={rec['set_id']} => [{dense['lam_min']:.6g},{dense['lam_max']:.6g}] all_ok={dense['all_ok']}")

    data = {
        'metadata': {
            'n': 3,
            'K': 2,
            'symmetry': 'cyclic +1 eigenspace (state-level cyclic invariance, dimension 4)',
            'sampling': 'uniform random subsets of the 63 non-identity Hermitian 3-qubit Paulis, ignoring global sign',
            'elapsed_seconds': time.time() - t0,
            'sizes': args.sizes,
            'sets_per_size': args.sets_per_size,
            'grid_points': args.grid_points,
            'tol_kl': args.tol_kl,
            'seed': args.seed,
        },
        'summary': summarize(records),
        'records': records,
    }
    with open(args.output, 'w') as f:
        json.dump(data, f, indent=2)
    print('\nWrote', args.output)
    print(json.dumps(data['summary'], indent=2))

if __name__ == '__main__':
    main()
