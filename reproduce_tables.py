"""Generate Tables I–IV in a new directory. Run from a checkout with tables/search-requirements.txt installed."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", nargs="+", choices=("I","II","III","IV"), default=["I","II","III","IV"])
    p.add_argument("--out", type=Path, default=Path("reproduced"))
    p.add_argument("--jobs", type=int, default=1, help="Number of local CPU worker processes.")
    p.add_argument("--include-batches", action="store_true",
                   help="Also regenerate the original Table I/II random populations and small source batches.")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive.")
    scripts = Path(__file__).resolve().parent / "tables"
    out = args.out.resolve()
    for table in args.tables:
        if (out/table).exists() and any((out/table).iterdir()):
            p.error(f"Choose a new output directory for this run: {out/table}")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for table in dict.fromkeys(args.tables):
        folder = out/table
        search = "search_examples.py" if table in ("I","II") else "search_families.py"
        subprocess.run([sys.executable, str(scripts/search), table, "--out", str(folder),
                        "--jobs", str(args.jobs)], check=True, env=env)
        subprocess.run([sys.executable, str(scripts/"render_search.py"), table, str(folder)], check=True, env=env)
        print(f"Table {table}: {folder/'table.md'}", flush=True)
        if args.include_batches and table in ("I","II"):
            subprocess.run([sys.executable, str(scripts/"search_populations.py"), table,
                            str(folder/"populations")], check=True, env=env)


if __name__ == "__main__":
    main()
