"""Unrestricted search over two orthonormal complex vectors on nine qubits."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from numerics_823.pauli_search import (
    correct,
    pauli_actions,
    polar,
    residual_loss,
    search,
    verify,
)

ACTIONS = None
BASE_SEED = 9234400


def trial(job):
    global ACTIONS
    if ACTIONS is None:
        ACTIONS = pauli_actions(9)
    index, seed, target, anchor_path, mode = job
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(512, 2)) + 1j * rng.normal(size=(512, 2))
    frame = polar(noise)[0]
    if anchor_path:
        with np.load(anchor_path) as witness:
            frame = polar(witness["frame"] + (0.04, 0.18, 0.5, 0.9)[index % 4] * frame)[
                0
            ]
    initial = verify(frame)
    steps = 0
    if mode == "max":
        schedule = [(0.015, 850), (0.001, 600), (0.00007, 600), (0.000004, 650)]
    else:
        schedule = [(0.05, 1800)]
    for weight, limit in schedule:
        frame, k, _ = search(frame, ACTIONS, target, weight, limit)
        steps += k
    pre = verify(frame)
    frame = correct(frame, ACTIONS, target=target if mode == "target" else None)
    stats = verify(frame)
    ok = max(stats["max_kl"], stats["orthogonality"]) < 1e-8
    if mode == "target":
        ok = ok and abs(stats["s"] - target) < 1e-8
    record = dict(
        index=index,
        seed=seed,
        mode=mode,
        anchor=anchor_path,
        target=target,
        initial_s=initial["s"],
        iterations=steps,
        before_s=pre["s"],
        before_kl=pre["max_kl"],
        accepted=bool(ok),
        **stats
    )
    return record, frame


def check_archive(directory):
    records = json.loads((directory / "runs.json").read_text(encoding="utf8"))
    with np.load(directory / "frames.npz") as saved:
        for index, (record, frame) in enumerate(zip(records, saved["frames"], strict=True)):
            stats = verify(frame)
            if record["index"] != index or not all(
                np.isclose(value, record[key], atol=1e-10, rtol=0)
                for key, value in stats.items()
            ):
                raise ValueError(f"Frame {index} disagrees with the recorded metrics")
            accepted = max(stats["max_kl"], stats["orthogonality"]) < 1e-8
            if record["mode"] == "target":
                accepted = accepted and abs(stats["s"] - record["target"]) < 1e-8
            if accepted != record["accepted"]:
                raise ValueError(f"Frame {index} disagrees with the recorded acceptance decision")
    print(f"Verified {len(records)} frames in {directory}: {sum(r['accepted'] for r in records)} accepted.")


def main():
    global ACTIONS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Verify an existing run from its saved frames.")
    parser.add_argument("--starts", type=int, default=18)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--anchor", help="Optional NPZ with a 512-by-2 frame")
    parser.add_argument(
        "--targets",
        nargs="+",
        type=float,
        help="Run a target sweep instead of maximizing",
    )
    parser.add_argument("--max-target", type=float, default=25)
    args = parser.parse_args()
    if args.check:
        check_archive(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    ACTIONS = pauli_actions(9)
    residual_loss(np.zeros((2, 512), dtype=complex), *ACTIONS, 1.0, 0.01)
    values = args.targets if args.targets else [args.max_target] * args.starts
    mode = "target" if args.targets else "max"
    jobs = [
        (i, args.seed + i, target, args.anchor, mode) for i, target in enumerate(values)
    ]
    records, frames = [], []
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=get_context("spawn" if os.name == "nt" else "fork")
    ) as pool:
        for record, frame in pool.map(trial, jobs):
            records.append(record)
            frames.append(frame)
            print(
                record["index"],
                "s",
                record["s"],
                "KL",
                record["max_kl"],
                "accepted",
                record["accepted"],
                flush=True,
            )
    np.savez_compressed(args.out / "frames.npz", frames=frames)
    (args.out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
    check_archive(args.out)


if __name__ == "__main__":
    main()
