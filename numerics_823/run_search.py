"""Rerun the unrestricted eight-qubit search, or verify its saved frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from families import DICKE_MAX, exact_frame
from pauli_search import correct, pauli_actions, polar, residual_loss, search, verify

HERE = Path(__file__).resolve().parent
SEED = 8232026
TOL = 1e-8
ACTIONS = None


def random_frame(rng):
    raw = rng.normal(size=(256, 2)) + 1j * rng.normal(size=(256, 2))
    return polar(raw)[0]


def run_trial(job):
    global ACTIONS
    if ACTIONS is None:
        ACTIONS = pauli_actions()
    index, kind, family, target, work = job
    rng = np.random.default_rng(SEED + index)
    frame = random_frame(rng)
    if family != "haar":
        if family == "pi_perturbed":
            initial = np.load(HERE / "results" / "upper_endpoint.npz")["frame"]
            noise = (0.02, 0.15, 0.4, 0.8)[index % 4]
        else:
            initial = exact_frame((0.0, 1.0, 5.0, 8.0, 9.4, DICKE_MAX)[index % 6])
            noise = (0.04, 0.2, 0.55)[index % 3]
        frame = polar(initial + noise * frame)[0]
    initial_s = verify(frame)["s"]
    iterations = evaluations = 0
    if kind == "maximize":
        # The deliberately high target makes the objective favor larger s over
        # the observed range. Relax the target penalty, then restore exact detection.
        schedule = ((0.05, 850), (0.005, 500), (0.00035, 600), (0.00002, 700))
    else:
        schedule = ((0.05, 1400),)
    for weight, limit in schedule:
        frame, it, ne = search(frame, ACTIONS, target, weight=weight, maxiter=limit)
        iterations += it
        evaluations += ne
    before = verify(frame)
    frame = correct(frame, ACTIONS, target=target if kind == "target" else None)
    record = dict(
        index=index,
        kind=kind,
        start=family,
        seed=SEED + index,
        target=target,
        initial_s=initial_s,
        iterations=iterations,
        evaluations=evaluations,
        before_correction_s=before["s"],
        before_correction_kl=before["max_kl"],
        **verify(frame),
    )
    record["accepted"] = bool(
        record["max_kl"] < TOL
        and record["orthogonality"] < TOL
        and (kind != "target" or abs(record["s"] - target) < TOL)
    )
    np.save(Path(work) / f"{index}.npy", frame)
    return record


def check_archive(out):
    report = json.loads((out / "unrestricted.json").read_text())
    errors = []
    with np.load(out / "unrestricted_frames.npz") as archive:
        for row, frame in zip(report, archive["frames"], strict=True):
            metrics = verify(frame)
            if any(abs(metrics[k] - row[k]) > 1e-9 for k in metrics):
                errors.append(row["index"])
            ok = (
                metrics["max_kl"] < TOL
                and metrics["orthogonality"] < TOL
                and (row["kind"] != "target" or abs(metrics["s"] - row["target"]) < TOL)
            )
            if ok != row["accepted"]:
                errors.append(row["index"])
    if errors:
        raise ValueError(f"verification failed for trials {errors}")
    print(
        f"Independently reproduced all metrics and acceptance decisions on {len(report)} saved frames."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_archive(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    # Compile once before forking worker processes. No on-disk JIT cache.
    rng = np.random.default_rng(SEED)
    residual_loss(
        np.ascontiguousarray(random_frame(rng).T), *pauli_actions(), 3.0, 0.05
    )
    with TemporaryDirectory() as work:
        jobs = []
        for i in range(54):
            start = ("haar", "pi_perturbed", "family_perturbed")[min(i // 18, 2)]
            jobs.append((i, "maximize", start, 10.5, work))
        targets = [
            0.0,
            0.25,
            0.5,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            8.5,
            9.0,
            9.3,
            9.5,
            9.7,
            9.75,
            9.8,
            9.85,
            9.86,
            9.865,
            9.9,
            10.0,
            10.2,
            10.32,
        ]
        for family in ("haar", "pi_perturbed"):
            for target in targets:
                jobs.append((len(jobs), "target", family, target, work))
        # All threading runtimes are single-threaded. Fork shares Numba's read-only JIT.
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            records = []
            for record in pool.map(run_trial, jobs, chunksize=1):
                records.append(record)
                print(
                    f"{record['index']:3} {record['kind']:8} {record['start']:17} "
                    f"s={record['s']:.9f}  KL={record['max_kl']:.1e}  "
                    f"accepted={record['accepted']}",
                    flush=True,
                )
        with (args.out / "unrestricted.json").open("w") as file:
            json.dump(records, file, indent=2)
            file.write("\n")
        frames = np.stack([np.load(Path(work) / f"{r['index']}.npy") for r in records])
        np.savez_compressed(args.out / "unrestricted_frames.npz", frames=frames)
    check_archive(args.out)


if __name__ == "__main__":
    main()
