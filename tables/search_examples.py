"""Search the fixed Pauli tuples printed in Tables I and II from fresh initializations."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from table_I import random_n3_pauli_lambda_scan as unrestricted
from table_II import random_n3_cyclic_plus1_scan as cyclic


# Inputs identify the examples; no endpoint or expected category is supplied.
TABLE_I = (
    ("YXY ZXZ IZX ZYZ YIZ XXZ", 155907, 21),
    ("ZZY IIZ IXZ IIX ZZX IYY XIX", 155908, 21),
    ("ZXX IXY XIX YIY YIZ ZIY YZI IIZ", 155909, 21),
)
# Per-tuple seeds follow the source batch convention seed*1000 + 100*m + index.
TABLE_II = (
    ("XXX IZX IXI YYI YIZ", 20260420*1000 + 502, 9),
    ("XXI YXZ ZZZ YIX IZI IYZ", 314159*1000 + 601, 7),
    ("XIY ZXY YYZ XXY ZXI", 20260420*1000 + 500, 9),
    ("IIX YIX IYX YYZ XIX XXY", 314159*1000 + 604, 7),
    ("IZX XIY XIZ IXZ IYI", 314159*1000 + 500, 7),
    ("XYI XZY YIZ IZZ XIX IXX", 20260419*1000 + 600 + 794, 9),
    ("YXX XXI YXZ YIX IZI", 314159*1000 + 501, 7),
    ("YXX YYI ZII IIZ IZY YIX", 314159*1000 + 602, 7),
)


def run_example(job):
    table, row, (words, seed, points), outdir = job
    torch.set_num_threads(1)
    if table == "I":
        labels, errors = unrestricted.hermitian_pauli_basis(3)
        ids = [labels.index(w) for w in words.split()]
        result = unrestricted.scan_one_set(errors, ids, K=2, grid_points=points, seed=seed)
    else:
        labels, all_errors = cyclic.reduced_errors_full()
        errors = all_errors[[labels.index(w) for w in words.split()]]
        feasibility = cyclic.feasibility_only(errors, 2, seed=seed, tol_kl=1e-7)
        result = dict(feasible=feasibility["feasible"], feas_kl=feasibility["feas_kl"])
        if result["feasible"]:
            result.update(cyclic.endpoint_and_scan(errors, 2, seed, feasibility["theta"], 1e-7, points))
    record = dict(table=table, row=row, words=words, seed=seed, grid_points=points,
                  torch=str(torch.__version__), result=result)
    (outdir / f"row_{row}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    validated = [p["lam2"] for p in result.get("scans", []) if p["ok"]]
    for side in ("min", "max"):
        if result.get(f"best{side}_kl", float("inf")) <= 1e-7:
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
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = TABLE_I if args.table == "I" else TABLE_II
    jobs = [(args.table, i, row, args.out) for i, row in enumerate(rows, 1)]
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
