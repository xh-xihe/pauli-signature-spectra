"""Search the fixed Pauli tuples printed in Tables I and II from fresh initializations."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import torch
from search_config import load_rows, save_config
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solvers"))
import sample_unrestricted_tuples as unrestricted
import sample_cyclic_tuples as cyclic


def run_example(job):
    c, outdir = job
    table, row, seed, points = c["table"], c["row"], c["seed"], c["grid_points"]
    words = " ".join(c["paulis"])
    tol = c["kl_tolerance"]
    torch.set_num_threads(1)
    if table == "I":
        labels, errors = unrestricted.hermitian_pauli_basis(c["n"])
        ids = [labels.index(w) for w in words.split()]
        result = unrestricted.scan_one_set(errors, ids, K=c["k"], grid_points=points, seed=seed,
                                           tol_kl=tol, mu=c["kl_weight"], protocol=c)
    else:
        labels, all_errors = cyclic.reduced_errors_full()
        errors = all_errors[[labels.index(w) for w in words.split()]]
        feasibility = cyclic.feasibility_only(errors, 2, seed=seed, tol_kl=tol, protocol=c)
        result = dict(feasible=feasibility["feasible"], feas_kl=feasibility["feas_kl"])
        if result["feasible"]:
            result.update(cyclic.endpoint_and_scan(errors, 2, seed, feasibility["theta"], tol, points, protocol=c))
    config_file = f"row_{row}.config.json"
    save_config(c, outdir / config_file)
    record = dict(config=config_file, table=table, row=row, words=words, seed=seed, grid_points=points,
                  torch=str(torch.__version__), result=result)
    (outdir / f"row_{row}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    validated = [p["lam2"] for p in result.get("scans", []) if p["ok"]]
    for side in ("min", "max"):
        if result.get(f"best{side}_kl", float("inf")) <= tol:
            validated.append(result[f"lam_{side}"])
    summary = dict(row=row, paulis=words, feasible=result["feasible"], seed=seed,
                   min_s=min(validated, default=None), max_s=max(validated, default=None),
                   hits=sum(p["ok"] for p in result.get("scans", [])),
                   targets=len(result.get("scans", [])), achieved_s=sorted(validated))
    print(table, row, summary["min_s"], summary["max_s"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=("I", "II"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, args.out) for c in load_rows(args.table, args.config)]
    if args.jobs == 1:
        results = list(map(run_example, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_example, jobs))
    with (args.out / "table.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
