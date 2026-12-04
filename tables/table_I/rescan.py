"""Repeat the three Table I scans with fixed tuples and record every grid point."""
import argparse
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "solvers"))
import sample_unrestricted_tuples as scan

ROWS = [
    "YXY ZXZ IZX ZYZ YIZ XXZ",
    "ZZY IIZ IXZ IIX ZZX IYY XIX",
    "ZXX IXY XIX YIY YIZ ZIY YZI IIZ",
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "representatives.json")
    args = parser.parse_args()
    scan.torch.set_num_threads(1)
    labels, matrices = scan.hermitian_pauli_basis(3)
    records = []
    for i, words in enumerate(ROWS):
        seed = 155907 + i
        terms = words.split()
        fit = scan.scan_one_set(matrices, [labels.index(s) for s in terms],
                                K=2, grid_points=21, seed=seed, protocol={"optimizer": {"gram_tolerance": 1e-8}})
        records.append({"labels": terms, "seed": seed, "result": fit})
        print(i + 1, fit["feasible"], fit.get("lam_min"), fit.get("lam_max"),
              sum(point["ok"] for point in fit.get("scans", [])), flush=True)
    report = {"description": "Independent fixed-tuple rescan using fresh seeds",
              "score": "s = (lambda*)^2", "grid_points": 21, "tol_kl": 1e-7,
              "torch": str(scan.torch.__version__), "records": records}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
