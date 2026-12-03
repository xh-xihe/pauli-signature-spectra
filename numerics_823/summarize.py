"""Verify the archived frames and plot certified coverage and numerical samples."""

import argparse
import json
from pathlib import Path

import numpy as np

from families import DICKE_MAX, exact_frame
from pauli_search import verify


def plot_range(out, summary, full_scores, pi_scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]}
    )
    blue, green, purple, red = "#245f82", "#167652", "#735da1", "#ad4541"
    grid = summary["target_trials"]
    cap = float(summary["certified_s_enclosure_for_one_code"][0])
    branch_color = "#b85b12"
    for ax in axes:
        ax.plot([0, DICKE_MAX], [3, 3], color=green, lw=4, solid_capstyle="butt")
        ax.plot([DICKE_MAX, cap], [3, 3], color=branch_color, lw=4, solid_capstyle="butt")
        ax.scatter([0, DICKE_MAX, cap], [3, 3, 3], s=21,
                   color=[green, branch_color, branch_color], zorder=3)
        for scores, height, color in [(full_scores, 2, blue), (pi_scores, 1, purple)]:
            ax.plot(scores, height * np.ones(len(scores)), "|", ms=10, color=color)
        for key, marker, color in [
            ("accepted_targets", "o", green),
            ("failed_targets", "x", red),
        ]:
            values = grid[key]
            ax.scatter(values, np.zeros(len(values)), marker=marker, color=color, s=21)
        ax.axvline(cap, ls="--", lw=1, color="#444444", zorder=0)
        ax.set_ylim(-0.58, 3.57)
        ax.set_xlabel(r"Squared signature  $s=A_1+A_2$")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", lw=0.5, alpha=0.22)
    axes[0].set_yticks(
        [3, 2, 1, 0],
        ["Proven coverage", "Full-space samples", "Symmetric samples", "Target trials"],
    )
    axes[0].set(
        xlim=(-0.17, 10.53), xticks=np.arange(0, 11, 2), title="Full search range"
    )
    axes[1].set(
        xlim=(9.705, 9.907),
        xticks=[9.72, 9.76, 9.80, 9.84, 9.88],
        title="Near the high-scoring code",
    )
    axes[1].text(DICKE_MAX + 0.001, 3.15, r"$68/7$", ha="left", fontsize=9)
    axes[1].text(cap - 0.002, 3.15, r"$s_{\rm high}\!\approx\!9.863213$",
                 ha="right", fontsize=9)
    axes[1].ticklabel_format(axis="x", useOffset=False)
    legend = [Line2D([], [], lw=3, color=green, label="Closed-form families"),
              Line2D([], [], lw=3, color=branch_color, label="Certified Dicke-basis family")]
    legend += [
        Line2D([], [], marker=m, ls="none", color=c, label=label)
        for m, c, label in [("o", green, "Target reached"), ("x", red, "Target missed")]
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.24, top=0.9, wspace=0.15)
    fig.savefig(out / "range.png", dpi=170)
    plt.close(fig)


def checked_frames(path, array_key, scores):
    with np.load(path) as archive:
        results = [verify(frame) for frame in archive[array_key]]
    if len(results) != len(scores) or not np.allclose(
        [r["s"] for r in results], scores, rtol=0, atol=1e-9
    ):
        raise ValueError(f"Saved scores disagree with the frames in {path}")
    if max(max(r["orthogonality"], r["max_kl"]) for r in results) > 1e-8:
        raise ValueError(f"Feasibility check failed for {path}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()
    out = args.out
    trials = json.loads((out / "unrestricted.json").read_text())
    maximizers = [r for r in trials if r["kind"] == "maximize" and r["accepted"]]
    targets = [r for r in trials if r["kind"] == "target"]
    full_records = json.loads((out / "continuation.json").read_text())["frames"]
    full_scores = [r["s"] for r in full_records]
    full = checked_frames(out / "continuation_frames.npz", "frames", full_scores)
    with np.load(out / "pi_path.npz") as archive:
        pi_scores = archive["objective"]
    pi = checked_frames(out / "pi_path.npz", "frame", pi_scores)
    with np.load(out / "upper_endpoint.npz") as archive:
        upper = verify(archive["frame"])
    lower_frame = exact_frame(0.0)
    lower = verify(lower_frame)
    if (
        max(lower["s"], lower["max_kl"], upper["max_kl"], upper["orthogonality"])
        > 1e-12
    ):
        raise ValueError("Endpoint witness failed")
    lower_path = out / "lower_endpoint.npz"
    if lower_path.exists():
        with np.load(lower_path) as archive:
            if not np.array_equal(archive["frame"], lower_frame):
                raise ValueError("Saved zero endpoint differs from the analytic frame")
    else:
        np.savez_compressed(lower_path, frame=lower_frame)
    unique_targets = lambda passed: sorted(
        {r["target"] for r in targets if r["accepted"] == passed}
    )
    summary = {
        "code": {
            "physical_qubits": 8,
            "logical_dimension": 2,
            "minimum_distance_at_least": 3,
        },
        "units": "s = A1+A2 = (lambda*)^2",
        "exact_minimum_s": 0,
        "lower_witness_verification": lower,
        "candidate_upper": upper,
        "certified_s_enclosure_for_one_code": [
            "9.863213184099290",
            "9.863213184099300",
        ],
        "global_upper_optimality_proven": False,
        "exactly_covered_s_interval": ["0", "s_high"],
        "closed_form_s_interval": ["0", "68/7"],
        "certified_pi_family": {
            "attained_s_interval": ["68/7", "s_high"],
            "s_high_definition": "Squared signature of the real high anchor enclosed above",
            "verified_parameter_interval": ["0", "19/100"],
            "rational_cells": 190,
            "proof": "../permutation_invariant/pi_family_proof.md",
            "verifier": "../permutation_invariant/pi_family.py",
        },
        "maximization": {
            "trials": sum(r["kind"] == "maximize" for r in trials),
            "accepted": len(maximizers),
            "accepted_by_start": {
                start: sum(r["start"] == start for r in maximizers)
                for start in sorted({r["start"] for r in maximizers})
            },
            "accepted_s_range": [
                min(r["s"] for r in maximizers),
                max(r["s"] for r in maximizers),
            ],
            "largest_kl_residual": max(r["max_kl"] for r in maximizers),
        },
        "target_trials": {
            "trials": len(targets),
            "accepted": sum(r["accepted"] for r in targets),
            "accepted_targets": unique_targets(True),
            "failed_targets": unique_targets(False),
            "acceptance_tolerance": 1e-8,
        },
        "full_space_continuation": {
            "frames": len(full),
            "s_range": [min(full_scores), max(full_scores)],
            "largest_kl_residual": max(r["max_kl"] for r in full),
            "minimum_adjacent_overlap": min(r["overlap"] for r in full_records),
        },
        "symmetric_continuation": {
            "frames": len(pi),
            "s_range": [float(min(pi_scores)), float(max(pi_scores))],
            "largest_kl_residual": max(r["max_kl"] for r in pi),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_range(out, summary, full_scores, pi_scores)


if __name__ == "__main__":
    main()
