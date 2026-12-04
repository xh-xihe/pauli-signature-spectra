"""Render the fresh search and independently remeasure the saved Table III/IV frames."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pauli_families import MODES, pauli_words
from search import accepted, branches, operators, restore_target, run_trial, seed_for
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
            rows.append([row["row"], row["paulis"], cell, f"{hits}/{total}" if total else "–"])
    write_markdown(folder/"table.md", ["Row", "Pauli tuple", "Measured scalar norm", "Grid hits"], rows)


def read_family(folder, modes):
    all_frames = []
    for mode in modes:
        data = json.loads((folder/f"{mode}.json").read_text(encoding="utf8"))
        n, k = data["n"], data["k"]
        if data["row"].startswith("E"):
            family = data["row"].split("_")[0]
        elif data["row"].endswith("_d2"):
            family = "d2"
        else:
            first = data["row"].split("_")[0]
            family = "mixed" if first == "r-" else first
        words = pauli_words(n, family)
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
                if (not accepted(measured, r["target_s"]) or abs(measured["s"]-r["s"]) > 2e-8
                        or check_symmetry(v, n, mode, gens) > 2e-8):
                    raise ValueError(f"Invalid frame in {folder.name}/{mode}/{r['frame']}")
                all_frames.append((measured["s"], v, f"{mode}.npz/{r['frame']}"))
    return SimpleNamespace(n=n, k=k, family=family), actions, all_frames


def families(folder, table):
    modes = MODES if table == "IV" else MODES[:3]
    with (folder/"table.csv").open(encoding="utf8", newline="") as handle:
        names = list(dict.fromkeys(r["row"] for r in csv.DictReader(handle)))
    expected = 4 if table == "III" else 14
    if len(names) != expected:
        raise ValueError(f"Expected {expected} rows in Table {table}")
    rows, cells = [], []
    if table == "IV":
        def sort_key(name):
            r, n, k, d = name.split("_")
            return (d != "d2", int(n[1:]), int(k[1:]), 0 if r == "r-" else int(r[1:]))
        names.sort(key=sort_key)
    for name in names:
        current = folder/name
        case, actions, all_frames = read_family(current, modes)
        ops = operators(case.n, case.family)
        new_frames = {}
        report = []
        for mode in modes:
            gens = generator_maps(case.n, mode)
            pool = sorted((p for p in all_frames if check_symmetry(p[1], case.n, mode, gens) <= 2e-8),
                          key=lambda p:p[0])
            lo, hi = (pool[0][0], pool[-1][0]) if pool else (None, None)
            cell = dict(row=name, mode=mode, min_s=lo, max_s=hi,
                        min_frame=pool[0][2] if pool else None, max_frame=pool[-1][2] if pool else None)
            probes = []
            if pool and hi - lo > 1e-5:
                sector_list = list(branches(case, mode))
                for i, target in enumerate(np.linspace(lo, hi, 9)[1:-1]):
                    closest = min(pool, key=lambda p:abs(p[0]-target))
                    hit = bool(abs(closest[0]-target) <= 2e-6)
                    item = dict(mode=mode, target_s=target, trials=[])
                    if hit:
                        item.update(achieved_s=closest[0], frame=closest[2])
                    else:
                        # Try a fresh random start as well as compatible witnesses
                        # from this run. No manuscript endpoint or construction is read.
                        for b in sector_list:
                            starts = []
                            for anchor in (closest, pool[0], pool[-1]):
                                x = coordinates(b, anchor[1])
                                if x is not None:
                                    starts.append((anchor[2], x))
                            for j, (source, x) in enumerate([*starts, ("random", None)]):
                                seed = seed_for("final-grid", name, mode, b.name, i, j)
                                _, v, trial_x = run_trial(b, ops, target, seed, x)
                                metrics = physical(v, actions)
                                refined = False
                                if (not accepted(metrics,target) and max(metrics["kl"], metrics["orth"]) < .02
                                        and abs(metrics["s"]-target) < .02):
                                    v = restore_target(b, ops, target, trial_x)
                                    metrics = physical(v, actions)
                                    refined = True
                                sym = check_symmetry(v, case.n, mode, gens)
                                hit = bool(accepted(metrics,target) and sym <= 2e-8)
                                item["trials"].append(dict(sector=b.name, seed=seed, start=source,
                                    **metrics, symmetry_error=sym, accepted=hit, least_squares=refined))
                                if hit:
                                    key = f"v{len(new_frames):04d}"
                                    new_frames[key] = v
                                    ref = f"interior.npz/{key}"
                                    pool.append((metrics["s"], v, ref))
                                    pool.sort(key=lambda p:p[0])
                                    item.update(achieved_s=metrics["s"], frame=ref)
                                    break
                            if hit:
                                break
                    item["hit"] = hit
                    probes.append(item)
            cell.update(grid_hits=sum(p["hit"] for p in probes), grid_targets=len(probes))
            cells.append(cell)
            report.extend(probes)
        if table == "IV":
            r, n, k, d = name.split("_")
            labels = [r[1:], n[1:], k[1:], "2" if d == "d2" else "-"]
        else:
            labels = [name.split("_")[0]]
        rows.append([*labels, *[value(c["min_s"], c["max_s"]) for c in cells[-len(modes):]]])
        (current/"grid.json").write_text(json.dumps(report, indent=1, allow_nan=False)+"\n", encoding="utf8")
        np.savez_compressed(current/"interior.npz", **new_frames)
    labels = ["r", "n", "K", "d"] if table == "IV" else ["Family"]
    write_markdown(folder/"table.md", [*labels, *[m.replace("_"," ") for m in modes]], rows)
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
