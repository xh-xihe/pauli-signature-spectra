"""Blind Table III/IV search using the authors' numqi models, followed by constrained refinement."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
import sys

for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codes"))
import numpy as np
import torch
import jhrv
from search import Block, Branch, accepted, polish, run_trial, seed_for, symmetry_error, validate
from extrema import coordinates, free_endpoint


def search_branch(model, name, n, k):
    if isinstance(model, jhrv.UnconstrainedModel):
        blocks = [Block((np.eye(2**n),), k)]
    elif isinstance(model, jhrv.EmbeddedModel):
        blocks = [Block((model.basis.numpy(),), k)]
    elif isinstance(model, jhrv.CyclicProjectorModel):
        ranks = [rank for rank in model.allocation if rank]
        blocks = [Block((b.numpy(),), r) for b, r in zip(model.basis_tensors, ranks, strict=True)]
    else:
        blocks = []
        ranks = [rank for rank in model.allocation if rank]
        for b, m, r in zip(model.block_bases, model.block_multiplicities, ranks, strict=True):
            blocks.append(Block(tuple(np.hsplit(b.numpy(), m)), r))
    return Branch(name, blocks)


def experiment(job):
    row, mode, repeats, folder = job
    torch.set_num_threads(1)
    named = isinstance(row, jhrv.NamedErrorSpec)
    row_name = row.name if named else row.tag
    entries = jhrv.build_named_error_ops(row, "detect") if named else jhrv.build_table_error_ops(row, "detect")
    # A physical Pauli contributes one coordinate, including in the mixed family.
    ops = np.stack([a for i, (_, a) in enumerate(entries)
                    if not any(np.array_equal(a, prev) for _, prev in entries[:i])])
    plan = jhrv.build_mode_backend_plan(row, mode, list(ops), jhrv.SearchConfig())
    frames, records, sectors = {}, [], []
    usable = []

    def record(v, sector, operation, seed, target=None, **metadata):
        stats = validate(v, ops)
        se = symmetry_error(v, mode, row.n)
        ok = bool(accepted(stats, target) and se <= 2e-8)
        entry = dict(sector=sector, operation=operation, seed=seed, target_s=target,
                     **stats, symmetry_error=se, accepted=ok, **metadata)
        if ok:
            key = f"v{len(frames):04d}"
            frames[key] = v.copy()
            entry["frame"] = key
        records.append(entry)
        return ok

    for spec in plan.branches:
        model = spec.model
        b = search_branch(model, spec.allocation, row.n, row.k)
        sectors.append(b.name)
        for direction, sign in (("min", 1), ("max", -1)):
            base = seed_for("native", row_name, mode, b.name, direction)
            model.set_lambda_target(direction)
            candidates = []
            if any(p.numel() for p in model.parameters()):
                callback = jhrv.numqi.optimize.MinimizeCallback(print_freq=0)
                jhrv.numqi.optimize.minimize(model, theta0="uniform", num_repeat=repeats,
                    tol=1e-15, maxiter=125, callback=callback, seed=base, print_every_round=0)
                with torch.no_grad():
                    for state in callback.history_state:
                        jhrv.numqi.optimize.set_model_flat_parameter(model, state["optim_x"])
                        candidates.append(model.build_code().numpy().copy())
            else:
                candidates.append(model.build_code().detach().numpy())
            for index, raw in enumerate(candidates):
                stats = validate(raw, ops)
                record(raw, b.name, "numqi_" + direction, base, restart=index)
                if stats["kl"] > .14:
                    continue
                x = coordinates(b, raw)
                if x is None:
                    raise RuntimeError(f"Sector coordinate mismatch: {row_name} {mode} {b.name}")
                v = free_endpoint(b, ops, x, sign)
                if sign == 1 and validate(v, ops)["s"] < 1e-6:
                    x0 = coordinates(b, v)
                    zero = b.expand(polish(b, ops, x0, 0.))
                    if record(zero, b.name, "zero", base, 0., restart=index):
                        usable.append((b, zero))
                if record(v, b.name, "refined_" + direction, base, restart=index):
                    usable.append((b, v))
        # The historical scan of this row returned only zero. Start new random
        # searches on a geometric grid independent of either reported endpoint.
        if not named and (row.r, row.n, row.k, mode) == (2, 5, 3, "unconstrained"):
            for target in (1/16, 1/8, 1/4, 1/2, 1.):
                base = 155907
                model.set_lambda_target(np.sqrt(target))
                callback = jhrv.numqi.optimize.MinimizeCallback(print_freq=0)
                jhrv.numqi.optimize.minimize(model, theta0="uniform", num_repeat=16, tol=1e-15,
                    maxiter=2200, callback=callback, seed=base, print_every_round=0)
                for index, state in enumerate(callback.history_state):
                    jhrv.numqi.optimize.set_model_flat_parameter(model, state["optim_x"])
                    raw = model.build_code().detach().numpy()
                    record(raw, b.name, "geometric_target", base, target, restart=index)
                    if validate(raw, ops)["s"] < 1e-5:
                        continue
                    x = coordinates(b, raw)
                    v = free_endpoint(b, ops, x, -1)
                    if record(v, b.name, "geometric_free_max", base, restart=index, initial_target_s=target):
                        usable.append((b, v))
                    # Restore feasibility near a high-scoring off-manifold point
                    # before repeating the constrained maximum search.
                    if validate(raw, ops)["s"] >= .8*target:
                        projected = b.expand(polish(b, ops, x, None))
                        if record(projected, b.name, "projected", base, restart=index, initial_target_s=target):
                            usable.append((b, projected))
                            v = free_endpoint(b, ops, coordinates(b, projected), -1)
                            if record(v, b.name, "projected_max", base, restart=index, initial_target_s=target):
                                usable.append((b, v))
    if usable:
        ranked = sorted(usable, key=lambda pair: validate(pair[1], ops)["s"])
        lo, hi = [validate(pair[1], ops)["s"] for pair in (ranked[0], ranked[-1])]
        # Use only endpoints found in this run for interior continuation.
        if hi - lo > 1e-5:
            anchors = [ranked[0], ranked[-1]]
            for i, target in enumerate(np.linspace(lo, hi, 9)[1:-1]):
                for b, start in sorted(anchors, key=lambda pair:abs(validate(pair[1],ops)["s"]-target)):
                    seed = seed_for(row_name, mode, b.name, "interior", i)
                    _, v, _ = run_trial(b, ops, target, seed, coordinates(b, start))
                    if record(v, b.name, "interior", seed, target):
                        anchors.append((b, v))
                        break
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(row=row_name, n=row.n, k=row.k, mode=mode, pauli_count=len(ops),
                sectors=sectors, numqi=version("numqi"), torch=version("torch"),
                numpy=version("numpy"), scipy=version("scipy"), restarts_per_direction=repeats,
                trials=records)
    (folder / (mode + ".json")).write_text(json.dumps(data, indent=1, allow_nan=False)+"\n", encoding="utf8")
    np.savez_compressed(folder / (mode + ".npz"), **frames)
    found = [r["s"] for r in records if r["accepted"]]
    grid = [r for r in records if r["operation"] == "interior"]
    result = dict(row=row_name, mode=mode, sectors=len(sectors), min_s=min(found, default=None),
                  max_s=max(found, default=None), interior_targets=len({r["target_s"] for r in grid}),
                  interior_hits=len({r["target_s"] for r in grid if r["accepted"]}))
    print(row_name, mode, result["min_s"], result["max_s"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", choices=("III","IV"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--row", nargs="+")
    p.add_argument("--mode", choices=jhrv.ALL_MODES)
    args = p.parse_args()
    if args.jobs < 1 or args.restarts < 1:
        p.error("Jobs and restarts must be positive.")
    named = args.table == "III"
    rows = list(jhrv.NAMED_ARTICLE_ERRORS if named else jhrv.PAPER_TABLE_ROWS)
    if not named:
        rows.sort(key=lambda row: (row.d != "2", row.n, row.k, row.r or 0))
    names = [r.name if named else r.tag for r in rows]
    if args.row and set(args.row) - set(names):
        p.error("Unknown row name")
    tasks = [(row, mode, args.restarts, args.out / name) for name, row in zip(names, rows)
             if not args.row or name in args.row for mode in jhrv.ALL_MODES[:3 if named else 5]
             if not args.mode or mode == args.mode]
    if not tasks:
        p.error("The selected mode is absent from this table.")
    if args.jobs == 1:
        results = list(map(experiment, tasks))
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            results = list(pool.map(experiment, tasks))
    if args.row or args.mode:
        return
    with (args.out / "table.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
