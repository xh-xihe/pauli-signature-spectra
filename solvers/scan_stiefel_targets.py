"""Search for codewords at prescribed squared Pauli signature scores."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path

import numqi
import numpy as np
import torch

from search_symmetry_sectors import TableRow, build_table_error_set, cyclic_orbit_basis


class StiefelTargetModel(torch.nn.Module):
    """Minimize the scalar-compression penalty and squared target error."""

    def __init__(self, row, mode):
        super().__init__()
        entries = build_table_error_set(row)[1:]  # The identity contributes no signature coordinate.
        if row.d == "asym" and row.r is not None:
            # Use site-ordered X,Y operators, followed by Z products in order of weight.
            entries.sort(key=lambda item: item[0].startswith("Z"))
        operators = torch.as_tensor(np.stack([op for _, op in entries]), dtype=torch.complex128)
        self.embedding = None
        if mode == "cyclic_basis":
            self.embedding = torch.as_tensor(cyclic_orbit_basis(row.n), dtype=torch.complex128)
            operators = torch.einsum("ab,mbc,cd->mad", self.embedding.mH, operators, self.embedding)
        dimension = operators.shape[-1]
        if not 1 <= row.k <= dimension:
            raise ValueError(f"Rank must be between 1 and the effective dimension {dimension}.")
        self.operators = operators
        self.manifold = numqi.manifold.Stiefel(dimension, row.k, dtype=torch.complex128)
        self.rank = row.k
        self.target_norm = None

    def forward(self, return_info=False):
        basis = self.manifold()
        compression = basis.mH @ self.operators @ basis
        diagonal = torch.diagonal(compression, dim1=1, dim2=2)
        off_diagonal = compression - torch.diag_embed(torch.diagonal(compression, dim1=1, dim2=2))
        off_loss = (off_diagonal.abs() ** 2).sum().real
        mean = diagonal.real.mean(dim=1, keepdim=True)
        diag_loss = ((diagonal.real - mean) ** 2).sum()
        signature = mean.squeeze(1)
        target_loss = (torch.dot(signature, signature) - self.target_norm ** 2) ** 2
        total = 10 * (off_loss + diag_loss) + target_loss
        if return_info:
            frame = basis if self.embedding is None else self.embedding @ basis
            return frame, compression, (total, off_loss, diag_loss, target_loss)
        return total


def search_target(model, target_s, seed, restarts, directory):
    model.target_norm = torch.tensor(np.sqrt(target_s), dtype=torch.float64)
    options = dict(theta0="uniform", num_repeat=restarts, tol=1e-15, print_freq=0,
                   early_stop_threshold=1e-14, print_every_round=0)
    callback = numqi.optimize.MinimizeCallback(print_freq=500, tag_print=False)
    numqi.optimize.minimize(model, seed=seed, callback=callback, **options)

    attempts = []
    selected = None
    selected_frame = None
    target_tolerance = 2e-6
    kl_threshold = 1e-12
    identity = np.eye(model.rank)
    with torch.no_grad():
        for index, state in enumerate(callback.history_state, start=1):
            numqi.optimize.set_model_flat_parameter(model, state["optim_x"])
            frame, compression, losses = model(return_info=True)
            frame, compression = frame.numpy(), compression.numpy()
            alpha = np.trace(compression, axis1=1, axis2=2).real / model.rank
            score = float(alpha @ alpha)
            total, offdiag, diag, target_loss = map(float, losses)
            kl_sum = offdiag + diag
            feasible = kl_sum < kl_threshold
            entry = dict(restart=index, s=score, error_s=abs(score - target_s), kl_sum=kl_sum,
                         max_kl=float(np.max(np.abs(compression - alpha[:, None, None] * identity))),
                         max_gram=float(np.max(np.abs(frame.conj().T @ frame - identity))),
                         total=total, target_loss=target_loss, feasible=feasible,
                         hit=feasible and abs(score - target_s) <= target_tolerance)
            attempts.append(entry)
            if feasible and (selected is None or target_loss < selected["target_loss"]):
                selected = entry
                selected_frame = frame.copy()

    results = dict(numqi=version("numqi"), torch=version("torch"), scipy=version("scipy"),
                   numpy=version("numpy"), seed=seed, torch_threads=torch.get_num_threads(),
                   optimization=options, target_s=target_s, target_tolerance_s=target_tolerance,
                   kl_threshold=kl_threshold, restarts_run=len(attempts),
                   hits=sum(a["hit"] for a in attempts), selected=selected, attempts=attempts)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    np.savez_compressed(directory / "frame.npz", **({} if selected is None else {"selected": selected_frame}))
    return dict(target_s=target_s, achieved_s=None if selected is None else selected["s"],
                target_loss=None if selected is None else selected["target_loss"],
                hits=results["hits"], restarts_run=len(attempts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--mode", choices=("unconstrained", "cyclic_basis"), default="unconstrained")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--zz-order", type=int, help="Include X and Y on each site and Z products through this weight.")
    family.add_argument("--mixed", action="store_true", help="Add XX, ZZ and both XZ placements to single-site Paulis.")
    parser.add_argument("--target-s", type=float, nargs="+", help="Explicit squared scores, optionally added to the grid.")
    parser.add_argument("--max-s", type=float, help="Upper squared score of an evenly spaced grid starting at zero.")
    parser.add_argument("--grid-points", type=int, help="Number of points for --max-s (default 100).")
    parser.add_argument("--restarts", type=int, default=50)
    parser.add_argument("--seed", type=int, default=155907)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Save the best feasible target loss versus squared target score.")
    args = parser.parse_args()
    if args.qubits < 1 or args.rank < 1 or args.restarts < 1 or args.seed < 0:
        parser.error("Qubit count, rank and restarts must be positive, and seed must be nonnegative.")
    if args.zz_order is not None and not 1 <= args.zz_order <= args.qubits:
        parser.error("--zz-order must be between 1 and --qubits.")
    if args.grid_points is not None and (args.max_s is None or args.grid_points < 2):
        parser.error("--grid-points requires --max-s and at least two points.")
    if args.max_s is None and args.target_s is None:
        parser.error("Specify --target-s or --max-s.")
    targets = args.target_s or []
    if args.max_s is not None:
        if not np.isfinite(args.max_s) or args.max_s < 0:
            parser.error("--max-s must be finite and nonnegative.")
        targets = sorted(set(targets).union(np.linspace(0, args.max_s, args.grid_points or 100).tolist()))
    if not all(np.isfinite(t) and t >= 0 for t in targets):
        parser.error("Squared targets must be finite and nonnegative.")
    if args.outdir.exists() and any(args.outdir.iterdir()):
        parser.error("Choose an empty output directory.")
    torch.set_num_threads(1)
    distance = "asym" if args.zz_order is not None or args.mixed else "2"
    model = StiefelTargetModel(TableRow(args.zz_order, args.qubits, args.rank, distance), args.mode)
    args.outdir.mkdir(parents=True, exist_ok=True)
    settings = dict(qubits=args.qubits, rank=args.rank, mode=args.mode, distance=distance,
                    zz_order=args.zz_order, targets_s=targets, base_seed=args.seed, restarts=args.restarts)
    (args.outdir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf8")
    summary = []
    for index, target in enumerate(targets):
        directory = args.outdir if len(targets) == 1 else args.outdir / f"target_{index:04d}"
        result = search_target(model, target, args.seed + index, args.restarts, directory)
        summary.append(result)
        print(f"s={target:g}: {result['hits']}/{result['restarts_run']} hits", flush=True)
    with (args.outdir / "grid.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    if args.plot:
        from matplotlib.figure import Figure

        figure = Figure()
        axes = figure.subplots()
        losses = [np.nan if row["target_loss"] is None else row["target_loss"] for row in summary]
        axes.plot(targets, losses, marker=".")
        axes.set(xlabel="Target squared signature", ylabel="Squared target error of best feasible frame")
        if any(value > 0 for value in losses):
            axes.set_yscale("symlog", linthresh=1e-16)
        figure.savefig(args.outdir / "target_loss.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
