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
    p.add_argument("--config", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    scanner = "random_n3_pauli_lambda_scan.py" if args.table == "I" else "random_n3_cyclic_plus1_scan.py"
    script = root/"codes"/scanner
    paths = [args.config] if args.config else sorted((root/"configs"/"populations").glob(args.table+"_*.json"))
    if not paths:
        p.error("No population configurations found.")
    config_dir = args.out/"configs"
    config_dir.mkdir(exist_ok=True)
    summaries = []
    for input_path in paths:
        c = json.loads(input_path.read_text(encoding="utf8"))
        if c["kind"] != "population" or c["table"] != args.table or (c["n"],c["k"]) != (3,2):
            p.error("Unsupported population configuration.")
        sizes, count, seed, points = c["sizes"], c["sets_per_size"], c["seed"], c["grid_points"]
        config_path = config_dir/input_path.name
        config_path.write_text(json.dumps(c, indent=2)+"\n", encoding="utf8")
        path = args.out / f"m{'-'.join(map(str,sizes))}_seed{seed}.json"
        subprocess.run([sys.executable, str(script), "--sizes", *map(str,sizes),
                        "--sets-per-size", str(count), "--seed", str(seed), "--grid-points",
                        str(points), "--output", str(path)], check=True)
        data = json.loads(path.read_text(encoding="utf8"))
        for m in sizes:
            rows = [r for r in data["records"] if r["m"] == m]
            summaries.append(dict(file=path.name, config="configs/"+config_path.name, size=m, seed=seed, tuples=len(rows),
                                  counts=count_records(rows, args.table)))
    (args.out/"counts.json").write_text(json.dumps(summaries, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
