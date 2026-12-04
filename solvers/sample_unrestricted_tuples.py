#!/usr/bin/env python3
"""
Random n=3 Pauli-set scan for the attainable lambda_*^2 range at K=2.

The search uses the following quantities:
- P is a rank-K projector on n qubits.
- A Pauli set E is "detectable" when P E_a P = alpha_a P for every E_a in E.
- lambda_*^2(P) = sum_a alpha_a^2 for the chosen tuple E=(E_1,...,E_m),
  here taken to be the full sampled set.

Numerically, the script:
1. Samples random subsets of Hermitian n-qubit Paulis (ignoring global signs).
2. Searches for a feasible rank-K projector by minimizing a KL residual.
3. Estimates lambda_min^2 and lambda_max^2 with penalized endpoint searches.
4. Scans a target grid between the endpoints and checks whether every target is hit
   within tolerance, i.e. whether the numerics are consistent with a closed interval.

Dependencies:
    numpy, torch

Example:
    python solvers/sample_unrestricted_tuples.py --n 3 --K 2 --sizes 6 7 8 \
        --sets-per-size 5 --grid-points 9 --output results.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass, asdict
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


def hermitian_pauli_basis(n: int) -> tuple[list[str], torch.Tensor]:
    """Return all non-identity Hermitian Pauli strings on n qubits, ignoring global signs."""
    p1 = one_qubit_paulis()
    labels: list[str] = []
    mats: list[np.ndarray] = []
    for word in itertools.product("IXYZ", repeat=n):
        label = "".join(word)
        if label == "I" * n:
            continue
        mat = p1[word[0]]
        for ch in word[1:]:
            mat = np.kron(mat, p1[ch])
        labels.append(label)
        mats.append(mat)
    return labels, torch.tensor(np.stack(mats), dtype=torch.complex128)


def polar_stiefel(theta: torch.Tensor) -> torch.Tensor:
    """Project a full-rank complex matrix to the Stiefel manifold via the polar factor."""
    gram = theta.conj().T @ theta
    evals, evecs = torch.linalg.eigh(gram)
    evals = torch.clamp(evals.real, min=1e-12)
    invsqrt = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.conj().T
    return theta @ invsqrt


def kl_and_lambda2(theta: torch.Tensor, errors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute:
      KL(theta)  = sum_a || Psi^† E_a Psi - alpha_a I ||_F^2
      lambda2    = sum_a alpha_a^2
    where alpha_a = Tr(Psi^† E_a Psi)/K and Psi is the polar-Stiefel frame.
    """
    psi = polar_stiefel(theta)
    K = psi.shape[1]
    eye_k = torch.eye(K, dtype=torch.complex128, device=psi.device)

    # M_a = Psi^† E_a Psi
    comps = torch.einsum("dk,adf,fl->akl", psi.conj(), errors, psi)
    alphas = torch.real(torch.diagonal(comps, dim1=-2, dim2=-1).sum(-1)) / K
    diff = comps - alphas[:, None, None] * eye_k
    kl = torch.sum(torch.abs(diff) ** 2).real
    lambda2 = torch.sum(alphas ** 2)
    return kl, lambda2, alphas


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
    """LBFGS over full-rank complex matrices with polar projection inside the objective."""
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
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            opt.zero_grad()
            kl, lam2, _ = kl_and_lambda2(theta, errors)
            if mode == "feas":
                loss = kl
            elif mode == "min":
                loss = mu * kl + lam2
            elif mode == "max":
                loss = mu * kl - lam2
            elif mode == "target":
                if target is None:
                    raise ValueError("target mode requires a target value")
                loss = mu * kl + (lam2 - target) ** 2
            else:
                raise ValueError(f"Unknown mode: {mode}")
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except Exception:
            # Keep the best iterate seen by LBFGS even if line search complains.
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
            if mode == "feas":
                loss = kl
            elif mode == "min":
                loss = mu * kl + lam2
            elif mode == "max":
                loss = mu * kl - lam2
            else:
                assert target is not None
                loss = mu * kl + (lam2 - target) ** 2

            cand = {
                "loss": float(loss),
                "kl": float(kl),
                "lam2": float(lam2),
                "theta": theta.detach().clone(),
                "alphas": alphas.detach().clone(),
            }
            if best is None or cand["loss"] < best["loss"]:
                best = cand

    if best is None:
        raise RuntimeError("Every restart ended without a valid orthonormal frame")
    return best


def _stage(protocol, name, restarts, iterations):
    restarts, iterations = protocol.get("stages", {}).get(name, (restarts, iterations))
    return dict(restarts=restarts, iters=iterations, optimizer=protocol.get("optimizer"))


def scan_one_set(
    all_paulis: torch.Tensor,
    pauli_indices: list[int],
    K: int = 2,
    grid_points: int = 9,
    tol_kl: float = 1e-7,
    mu: float = 800.0,
    seed: int = 0,
    protocol: dict | None = None,
) -> dict[str, Any]:
    """
    Scan one random Pauli set:
      - feasibility,
      - endpoint search,
      - target scan across [lambda_min^2, lambda_max^2].
    """
    protocol = protocol or {}
    errors = all_paulis[pauli_indices]

    feas = optimize_lbfgs(errors, K, mode="feas", **_stage(protocol, "feasibility", 8, 100), seed=seed)
    if feas["kl"] > tol_kl:
        return {"feasible": False, "feas_kl": float(feas["kl"])}

    bestmin = optimize_lbfgs(
        errors, K, mode="min", **_stage(protocol, "endpoint", 8, 100), mu=mu, seed=seed + 100,
        init_thetas=[feas["theta"]],
    )
    bestmax = optimize_lbfgs(
        errors, K, mode="max", **_stage(protocol, "endpoint", 8, 100), mu=mu, seed=seed + 200,
        init_thetas=[feas["theta"]],
    )

    # Harden endpoint search if needed.
    if bestmin["kl"] > tol_kl:
        bestmin = optimize_lbfgs(
            errors, K, mode="min", **_stage(protocol, "endpoint_retry", 16, 140), mu=2 * mu, seed=seed + 101,
            init_thetas=[bestmin["theta"], feas["theta"]],
        )
    if bestmax["kl"] > tol_kl:
        bestmax = optimize_lbfgs(
            errors, K, mode="max", **_stage(protocol, "endpoint_retry", 16, 140), mu=2 * mu, seed=seed + 201,
            init_thetas=[bestmax["theta"], feas["theta"]],
        )

    lam_min = float(bestmin["lam2"])
    lam_max = float(bestmax["lam2"])
    if lam_min > lam_max:
        lam_min, lam_max = lam_max, lam_min
        bestmin, bestmax = bestmax, bestmin

    width = lam_max - lam_min
    if width < 1e-10:
        return {
            "feasible": True,
            "lam_min": lam_min,
            "lam_max": lam_max,
            "width": width,
            "all_ok": True,
            "feas_kl": float(feas["kl"]),
            "bestmin_kl": float(bestmin["kl"]),
            "bestmax_kl": float(bestmax["kl"]),
            "scans": [],
        }

    targets = np.linspace(lam_min, lam_max, grid_points)
    target_tol = max(2e-3, 0.01 * max(1.0, width))

    scans: list[dict[str, Any]] = []
    warm_low = bestmin["theta"]
    warm_high = bestmax["theta"]
    warm_mid = feas["theta"]

    for i, t in enumerate(targets):
        best = optimize_lbfgs(
            errors, K, mode="target", target=float(t), **_stage(protocol, "target", 5, 100), mu=mu,
            seed=seed + 300 + i, init_thetas=[warm_low, warm_high, warm_mid],
        )
        ok = best["kl"] < tol_kl and abs(best["lam2"] - t) < target_tol
        if not ok:
            best = optimize_lbfgs(
                errors, K, mode="target", target=float(t), **_stage(protocol, "target_retry", 12, 140), mu=1.5 * mu,
                seed=seed + 600 + i, init_thetas=[best["theta"], warm_low, warm_high, warm_mid],
            )
            ok = best["kl"] < tol_kl and abs(best["lam2"] - t) < target_tol

        scans.append({
            "target": float(t),
            "lam2": float(best["lam2"]),
            "kl": float(best["kl"]),
            "ok": bool(ok),
        })

        if ok:
            warm_low = best["theta"]
            warm_mid = best["theta"]

    return {
        "feasible": True,
        "lam_min": lam_min,
        "lam_max": lam_max,
        "width": width,
        "all_ok": bool(all(s["ok"] for s in scans)),
        "feas_kl": float(feas["kl"]),
        "bestmin_kl": float(bestmin["kl"]),
        "bestmax_kl": float(bestmax["kl"]),
        "scans": scans,
    }


def categorize_endpoint(x: float, tol: float = 5e-3) -> str:
    for k in (0, 1, 2, 3, 4):
        if abs(x - k) < tol:
            return str(k)
    return f"{x:.4f}"


def run_experiment(
    n: int,
    K: int,
    sizes: list[int],
    sets_per_size: int,
    grid_points: int,
    seed: int,
) -> dict[str, Any]:
    labels, paulis = hermitian_pauli_basis(n)
    rng = random.Random(seed)

    all_results: list[dict[str, Any]] = []
    started = time.time()

    for m in sizes:
        for s in range(sets_per_size):
            idx = rng.sample(range(len(labels)), m)
            res = scan_one_set(paulis, idx, K=K, grid_points=grid_points, seed=seed * 1000 + 100 * m + s)
            record = {
                "m": m,
                "indices": idx,
                "labels": [labels[i] for i in idx],
                "result": res,
            }
            all_results.append(record)

            if res["feasible"]:
                print(f"m={m:2d} set={s:2d}  feasible   "
                      f"lambda_*^2 in [{res['lam_min']:.6g}, {res['lam_max']:.6g}]   "
                      f"interval_ok={res['all_ok']}")
            else:
                print(f"m={m:2d} set={s:2d}  infeasible?   best KL={res['feas_kl']:.3e}")

    # Summaries
    summary: dict[str, Any] = {
        "n": n,
        "K": K,
        "sizes": sizes,
        "sets_per_size": sets_per_size,
        "grid_points": grid_points,
        "seed": seed,
        "elapsed_seconds": time.time() - started,
        "total_sets": len(all_results),
        "feasible_sets": sum(1 for r in all_results if r["result"]["feasible"]),
        "interval_consistent_sets": sum(
            1 for r in all_results if r["result"]["feasible"] and r["result"]["all_ok"]
        ),
        "by_size": {},
    }

    for m in sizes:
        subset = [r for r in all_results if r["m"] == m]
        feas = [r for r in subset if r["result"]["feasible"]]
        summary["by_size"][str(m)] = {
            "total_sets": len(subset),
            "feasible_sets": len(feas),
            "interval_consistent_sets": sum(1 for r in feas if r["result"]["all_ok"]),
            "lam_min_categories": dict(Counter(categorize_endpoint(r["result"]["lam_min"]) for r in feas)),
            "lam_max_categories": dict(Counter(categorize_endpoint(r["result"]["lam_max"]) for r in feas)),
        }

    return {
        "metadata": {
            "n": n,
            "K": K,
            "sizes": sizes,
            "sets_per_size": sets_per_size,
            "grid_points": grid_points,
            "seed": seed,
            "sampling": "uniform random subsets of the non-identity Hermitian n-qubit Paulis, ignoring global signs",
            "optimizer": "torch LBFGS with polar Stiefel projection",
        },
        "summary": summary,
        "records": all_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3, help="number of qubits")
    parser.add_argument("--K", type=int, default=2, help="code dimension")
    parser.add_argument("--sizes", type=int, nargs="+", default=[6, 7, 8], help="sizes of random Pauli sets")
    parser.add_argument("--sets-per-size", type=int, default=5, help="number of random sets for each size")
    parser.add_argument("--grid-points", type=int, default=9, help="number of target values in the interval scan")
    parser.add_argument("--seed", type=int, default=1234, help="RNG seed")
    parser.add_argument("--output", type=str, default="sample_unrestricted_tuples_results.json", help="JSON output path")
    args = parser.parse_args()

    results = run_experiment(
        n=args.n,
        K=args.K,
        sizes=args.sizes,
        sets_per_size=args.sets_per_size,
        grid_points=args.grid_points,
        seed=args.seed,
    )
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote results to {args.output}")


if __name__ == "__main__":
    main()
