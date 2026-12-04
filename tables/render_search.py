"""Render the fresh search and independently remeasure the saved Table III/IV frames."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pauli_families import MODES
from search import accepted, branches, restore_target, run_trial, seed_for
from symmetry import operator_word
from search_config import load_config
from extrema import coordinates
from verify_frames import check_symmetry, generator_maps, pauli_actions, physical


def fmt(s):
    return f"{np.sqrt(s):.6f}".rstrip("0").rstrip(".")


def value(lo, hi):
    if lo is None:
        return "No accepted frame"
    return fmt(hi) if abs(hi-lo) < 1e-7 else f"[{fmt(lo)}, {fmt(hi)}]"


def write_markdown(path, headers, rows):
    lines = ["| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"]*len(headers), *rows]]
    path.write_text("\n".join(lines)+"\n", encoding="utf8")


def examples(folder):
    rows = []
    with (folder/"table.csv").open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            lo, hi = (float(row[k]) if row[k] else None for k in ("min_s", "max_s"))
            hits, total = int(row["hits"]), int(row["targets"])
            cell = value(lo, hi)
            if total and hits < total:
                samples = json.loads(row["achieved_s"])
                unique = sorted(set(map(fmt, samples)))
                cell = "Sampled {" + ", ".join(unique) + "}"
            rows.append([f"[{row['row']}](row_{row['row']}.config.json)", row["paulis"], cell, f"{hits}/{total}" if total else "–"])
    write_markdown(folder/"table.md", ["Row", "Pauli tuple", "Measured scalar norm", "Grid hits"], rows)


def read_family(folder, c):
    all_frames = []
    for mode in c["modes"]:
        data = json.loads((folder/f"{mode}.json").read_text(encoding="utf8"))
        n, k = data["n"], data["k"]
        words = c["paulis"]
        if (n,k,mode) != (c["n"],c["k"],data["mode"]):
            raise ValueError(f"Search output disagrees with configuration in {folder}/{mode}")
        actions = pauli_actions(words)
        if len(words) != data["pauli_count"]:
            raise ValueError(f"Wrong Pauli count in {folder.name}/{mode}")
        gens = generator_maps(n, mode)
        with np.load(folder/f"{mode}.npz", allow_pickle=False) as archive:
            for r in data["trials"]:
                if not r["accepted"]:
                    continue
                v = archive[r["frame"]]
                measured = physical(v, actions)
                if (not accepted(measured, r["target_s"], c["validation"]["max_matrix_entry"], c["validation"]["absolute_score_error"]) or abs(measured["s"]-r["s"]) > 2e-8
                        or check_symmetry(v, n, mode, gens) > c["validation"]["max_matrix_entry"]):
                    raise ValueError(f"Invalid frame in {folder.name}/{mode}/{r['frame']}")
                all_frames.append((measured["s"], v, f"{mode}.npz/{r['frame']}"))
    return SimpleNamespace(n=n, k=k), actions, all_frames


def grid_starts(sectors, pool, name, mode, target, index, retries):
    nearest = sorted(pool, key=lambda candidate: abs(candidate[0] - target))
    for branch in sectors:
        starts = []
        for _, v, key in (nearest[0], pool[0], pool[-1]):
            x = coordinates(branch, v)
            if x is not None:
                starts.append((key, x))
        starts.append(("random", None))
        for j, (key, x) in enumerate(starts):
            seed = seed_for("final-grid", name, mode, branch.name, index, j)
            yield branch, seed, key, x, .02, j

    # A stationary endpoint can have zero target gradient. Perturb nearby
    # frames within their sector and alternate with new random frames.
    for branch in sectors:
        anchors = []
        for _, v, key in nearest:
            x = coordinates(branch, v)
            if x is not None:
                anchors.append((key, x))
            if len(anchors) == 4:
                break
        for j in range(retries):
            seed = seed_for("grid-restart", name, mode, branch.name, index, j)
            x = branch.random(np.random.default_rng(seed))
            key = "random"
            if anchors and j % 3:
                key, center = anchors[j % len(anchors)]
                x = center + (.05 if j % 3 == 1 else .35)*x
            yield branch, seed, key, x, .2, j


def families(folder, table):
    with (folder/"table.csv").open(encoding="utf8", newline="") as handle:
        names = list(dict.fromkeys(r["row"] for r in csv.DictReader(handle)))
    configs = {name: load_config(folder/name/"config.json") for name in names}
    table_modes = [m for m in MODES if any(m in c["modes"] for c in configs.values())]
    rows, cells = [], []
    if table == "IV":
        def sort_key(name):
            c = configs[name]
            return (c["distance"] != 2, c["n"], c["k"], c["r"] or 0)
        names.sort(key=sort_key)
    for name in names:
        current = folder/name
        c = configs[name]
        modes = c["modes"]
        entry_tol = c["validation"]["max_matrix_entry"]
        score_tol = c["validation"]["absolute_score_error"]
        case, actions, all_frames = read_family(current, c)
        ops = np.stack([operator_word(tuple(w)) for w in c["paulis"]])
        new_frames = {}
        report = []
        for mode in modes:
            gens = generator_maps(case.n, mode)
            pool = sorted((p for p in all_frames if check_symmetry(p[1], case.n, mode, gens) <= entry_tol),
                          key=lambda p:p[0])
            lo, hi = (pool[0][0], pool[-1][0]) if pool else (None, None)
            cell = dict(row=name, mode=mode, config=f"{name}/config.json", min_s=lo, max_s=hi,
                        min_frame=pool[0][2] if pool else None, max_frame=pool[-1][2] if pool else None)
            probes = []
            if pool and hi - lo > 1e-5:
                sector_list = list(branches(case, mode))
                for i, target in enumerate(np.linspace(lo, hi, c["grid_points"])[1:-1]):
                    closest = min(pool, key=lambda p:abs(p[0]-target))
                    hit = bool(abs(closest[0]-target) <= score_tol)
                    item = dict(mode=mode, target_s=target, trials=[])
                    if hit:
                        item.update(achieved_s=closest[0], frame=closest[2])
                    else:
                        for b, seed, source, x, cutoff, restart in grid_starts(
                                sector_list, pool, name, mode, target, i, c["interior_retry_starts"]):
                            _, v, trial_x = run_trial(b, ops, target, seed, x)
                            metrics = physical(v, actions)
                            refined = (not accepted(metrics, target, entry_tol, score_tol)
                                       and max(metrics["kl"], metrics["orth"]) < cutoff
                                       and abs(metrics["s"] - target) < cutoff)
                            if refined:
                                v = restore_target(b, ops, target, trial_x)
                                metrics = physical(v, actions)
                            sym = check_symmetry(v, case.n, mode, gens)
                            hit = bool(accepted(metrics, target, entry_tol, score_tol) and sym <= entry_tol)
                            item["trials"].append(dict(sector=b.name, seed=seed, start=source,
                                restart=restart, **metrics, symmetry_error=sym, accepted=hit,
                                least_squares=bool(refined)))
                            if hit:
                                key = f"v{len(new_frames):04d}"
                                new_frames[key] = v
                                ref = f"interior.npz/{key}"
                                pool.append((metrics["s"], v, ref))
                                pool.sort(key=lambda p:p[0])
                                item.update(achieved_s=metrics["s"], frame=ref)
                                break
                    item["hit"] = hit
                    probes.append(item)
            cell.update(grid_hits=sum(p["hit"] for p in probes), grid_targets=len(probes))
            cells.append(cell)
            report.extend(probes)
        if table == "IV":
            labels = [c["r"] if c["r"] is not None else "-", c["n"], c["k"], c["distance"] or "-"]
        else:
            labels = [name.split("_")[0]]
        values = {entry["mode"]:value(entry["min_s"],entry["max_s"]) for entry in cells[-len(modes):]}
        rows.append([*labels, *[values.get(m, "Not requested") for m in table_modes], f"[JSON]({name}/config.json)"])
        (current/"grid.json").write_text(json.dumps(report, indent=1, allow_nan=False)+"\n", encoding="utf8")
        np.savez_compressed(current/"interior.npz", **new_frames)
    labels = ["r", "n", "K", "d"] if table == "IV" else ["Family"]
    write_markdown(folder/"table.md", [*labels, *[m.replace("_"," ") for m in table_modes], "Configuration"], rows)
    with (folder/"cells.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=("I","II","III","IV"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.table in ("I","II"):
        examples(args.folder)
    else:
        families(args.folder, args.table)
