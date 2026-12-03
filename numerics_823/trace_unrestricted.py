"""Numerically continue a feasible frame from the high-scoring code down in norm."""

import argparse
import json
from pathlib import Path
import os

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
from pauli_search import correct, pauli_actions, polar, search, verify


def align(frame, reference):
    u, _, vh = np.linalg.svd(frame.conj().T @ reference)
    return frame @ (u @ vh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = np.load(Path(__file__).resolve().parent / "results" / "upper_endpoint.npz")[
        "frame"
    ]
    actions = pauli_actions()
    rng = np.random.default_rng(823888)
    best = verify(start)
    # Use smaller displacements near both endpoints where the scalar has zero gradient.
    targets = (
        np.r_[
            np.linspace(best["lambda"] - 5e-6, 3.1, 17),
            np.linspace(3.085, 0.02, 156),
            0.015,
            0.01,
            0.005,
            0.001,
            0.0,
        ]
        ** 2
    )
    frames = [start]
    records = [dict(target=best["s"], overlap=1.0, **best)]
    failed = []
    for target in targets:
        current = frames[-1]
        dx = rng.normal(size=current.shape) + 1j * rng.normal(size=current.shape)
        predictor = current.copy()
        if len(frames) > 1:
            previous_s = records[-2]["target"]
            ratio = min(
                1.2,
                (target - records[-1]["target"]) / (records[-1]["target"] - previous_s),
            )
            predictor += ratio * (current - frames[-2])
        predictor = polar(predictor + 0.0001 * dx / np.linalg.norm(dx))[0]
        trial = correct(predictor, actions, target, steps=9)
        metrics = verify(trial)
        if metrics["max_kl"] > 2e-9 or abs(metrics["s"] - target) > 1e-8:
            trial, _, _ = search(predictor, actions, target, weight=0.12, maxiter=900)
            trial = correct(trial, actions, target, steps=20)
            metrics = verify(trial)
        if metrics["max_kl"] > 2e-9 or abs(metrics["s"] - target) > 1e-8:
            failed.append(dict(target=target, **metrics))
            print("Continuation stopped at", failed[-1], flush=True)
            break
        trial = align(trial, current)
        overlap = np.linalg.svd(current.conj().T @ trial, compute_uv=False)[-1].item()
        frames.append(trial)
        records.append(dict(target=target, overlap=overlap, **metrics))
    np.savez_compressed(args.out / "continuation_frames.npz", frames=frames)
    with (args.out / "continuation.json").open("w") as file:
        json.dump(dict(frames=records, failed=failed), file, indent=2)
        file.write("\n")
    print(
        f"Saved {len(frames)} frames; final s={records[-1]['s']:.12g}; "
        f"minimum adjacent principal overlap={min(r['overlap'] for r in records):.8f}."
    )
    for f, r in zip(frames, records):
        check = verify(f)
        if max(abs(check[k] - r[k]) for k in check) > 1e-9:
            raise ArithmeticError("Frame failed verification after alignment.")


if __name__ == "__main__":
    main()
