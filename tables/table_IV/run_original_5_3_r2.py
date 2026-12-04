"""Random-start target search using the original unrestricted five-qubit Stiefel model."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "codes"))

import numpy as np
import torch
import stifiel_check_pc as original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-s", type=float, default=0.22)
    parser.add_argument("--seed", type=int, default=155907)
    parser.add_argument("--restarts", type=int, default=original.optim_kwargs["num_repeat"])
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.target_s) or args.target_s < 0 or args.restarts < 1:
        parser.error("Provide a finite nonnegative squared target and at least one restart.")
    torch.set_num_threads(1)
    assert (original.TABLE_N, original.TABLE_K, original.TABLE_D, original.TABLE_R) == (5, 3, "asym", 2)
    errors = original.build_error_set_from_table_spec(5, 3, "asym", 2)
    operators = original.build_op_list_for_KL(errors, 5, "detect", True)
    assert len(operators) == 25
    model = original.DummyModel(operators, penalty=10)
    model.set_lambda_target(np.sqrt(args.target_s))
    options = dict(original.optim_kwargs, num_repeat=args.restarts, print_every_round=0)
    callback = original.numqi.optimize.MinimizeCallback(print_freq=500, tag_print=False)
    original.numqi.optimize.minimize(model, seed=args.seed, callback=callback, **options)

    attempts = []
    selected = None
    selected_frame = None
    target_tolerance = 2e-6
    with torch.no_grad():
        for index, state in enumerate(callback.history_state, start=1):
            original.numqi.optimize.set_model_flat_parameter(model, state["optim_x"])
            _, info = model(return_info=True)
            frame = info["code"].numpy()
            compression = info["lambda_ab_ij"].numpy()
            alpha = np.trace(compression, axis1=1, axis2=2).real / 3
            s = float(alpha @ alpha)
            total, offdiag, diag, target_loss = (float(x) for x in info["loss"])
            kl_sum = offdiag + diag
            feasible = kl_sum < original.constraint_threshold
            entry = dict(restart=index, s=s, error_s=abs(s - args.target_s),
                         kl_sum=kl_sum, max_kl=float(np.max(np.abs(compression - alpha[:, None, None] * np.eye(3)))),
                         max_gram=float(np.max(np.abs(frame.conj().T @ frame - np.eye(3)))),
                         total=total, target_loss=target_loss, feasible=feasible,
                         hit=feasible and abs(s - args.target_s) <= target_tolerance)
            attempts.append(entry)
            if feasible and (selected is None or target_loss < selected["target_loss"]):
                selected = entry
                selected_frame = frame.copy()

    results = dict(numqi=version("numqi"), torch=version("torch"), scipy=version("scipy"),
                   numpy=version("numpy"), seed=args.seed, torch_threads=1, optimization=options,
                   target_s=args.target_s, target_tolerance_s=target_tolerance,
                   kl_threshold=original.constraint_threshold, restarts_run=len(attempts),
                   hits=sum(a["hit"] for a in attempts), selected=selected, attempts=attempts)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "run.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    frames = {} if selected_frame is None else {"selected": selected_frame}
    np.savez_compressed(args.outdir / "frame.npz", **frames)
    print(f"{results['hits']}/{len(attempts)} hits. Selected: {selected}")


if __name__ == "__main__":
    main()
