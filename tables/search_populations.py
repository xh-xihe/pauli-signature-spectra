"""Replay the original random populations and report the observed counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys


def count_records(records, table):
    counts = Counter()
    for record in records:
        r = record["result"]
        if not r["feasible"]:
            category = "no feasible frame"
        elif max(r["bestmin_kl"], r["bestmax_kl"]) > 1e-7:
            category = "endpoint failed"
        elif table == "I":
            category = f"nearest integer upper squared score = {round(r['lam_max'])}"
        elif r["lam_max"] - r["lam_min"] <= 1e-3:
            category = "narrow"
        else:
            category = "wide, all targets hit" if r["all_ok"] else "wide, some targets missed"
        counts[category] += 1
    return dict(sorted(counts.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", choices=("I","II"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.table == "I":
        scanner = "random_n3_pauli_lambda_scan.py"
        batches = [([6,7,8], 334, 20260420, 21)]
    else:
        scanner = "random_n3_cyclic_plus1_scan.py"
        batches = [([5],1000,20260420,9), ([6],1000,20260419,9),
                   ([5],3,314159,7), ([6],10,314159,7)]
    script = Path(__file__).resolve().parents[1]/"codes"/scanner
    summaries = []
    for sizes, count, seed, points in batches:
        path = args.out / f"m{'-'.join(map(str,sizes))}_seed{seed}.json"
        subprocess.run([sys.executable, str(script), "--sizes", *map(str,sizes),
                        "--sets-per-size", str(count), "--seed", str(seed), "--grid-points",
                        str(points), "--output", str(path)], check=True)
        data = json.loads(path.read_text(encoding="utf8"))
        for m in sizes:
            rows = [r for r in data["records"] if r["m"] == m]
            summaries.append(dict(file=path.name, size=m, seed=seed, tuples=len(rows),
                                  counts=count_records(rows, args.table)))
    (args.out/"counts.json").write_text(json.dumps(summaries, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
