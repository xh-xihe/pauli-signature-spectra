"""Generate Tables I–IV in a new directory. Run from a checkout with tables/search-requirements.txt installed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--config", type=Path, help="Run a single row or random population using its JSON configuration.")
    selection.add_argument("--tables", nargs="+", choices=("I","II","III","IV"), default=["I","II","III","IV"])
    p.add_argument("--out", type=Path, default=Path("reproduced"))
    p.add_argument("--jobs", type=int, default=1, help="Number of local CPU worker processes.")
    p.add_argument("--include-batches", action="store_true",
                   help="Also regenerate the Table I/II random populations and small batches.")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive.")
    kind = "row"
    if args.config:
        if args.include_batches:
            p.error("--include-batches applies to an entire Table I or II run.")
        config = json.loads(args.config.read_text(encoding="utf8"))
        kind = config.get("kind", "row")
        if kind not in ("row", "population", "fixed_target"):
            p.error("Unknown experiment kind in the selected configuration.")
        args.tables = [config["table"]]
        if args.tables[0] not in ("I","II","III","IV"):
            p.error("Unknown table in the selected configuration.")
    scripts = Path(__file__).resolve().parent / "tables"
    out = args.out.resolve()
    for table in args.tables:
        if (out/table).exists() and any((out/table).iterdir()):
            p.error(f"Choose a new output directory for this run: {out/table}")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for table in dict.fromkeys(args.tables):
        folder = out/table
        if kind == "population":
            subprocess.run([sys.executable, str(scripts/"search_populations.py"), table,
                            str(folder/"populations"), "--config", str(args.config.resolve())],
                           check=True, env=env)
            continue
        if kind == "fixed_target":
            if (table, config["row"], config["mode"]) != ("IV","r2_n5_K3_dasym","unconstrained"):
                p.error("This fixed-target experiment uses the unrestricted five-qubit rank-three model.")
            destination = folder/"fixed_target"
            subprocess.run([sys.executable, str(scripts.parent/"solvers"/"scan_stiefel_targets.py"),
                            "--qubits", "5", "--rank", "3", "--zz-order", "2",
                            "--target-s", str(config["target_s"]), "--seed", str(config["seed"]),
                            "--restarts", str(config["restarts"]), "--outdir", str(destination)], check=True, env=env)
            (destination/"config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf8")
            continue
        search = "search_examples.py" if table in ("I","II") else "search_families.py"
        subprocess.run([sys.executable, str(scripts/search), table, "--out", str(folder),
                        "--jobs", str(args.jobs),
                        *(["--config", str(args.config.resolve())] if args.config else [])], check=True, env=env)
        subprocess.run([sys.executable, str(scripts/"render_search.py"), table, str(folder)], check=True, env=env)
        print(f"Table {table}: {folder/'table.md'}", flush=True)
        if args.include_batches and table in ("I","II"):
            subprocess.run([sys.executable, str(scripts/"search_populations.py"), table,
                            str(folder/"populations")], check=True, env=env)


if __name__ == "__main__":
    main()
