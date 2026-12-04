"""Independently verify stored witnesses from computational-basis Pauli actions."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from pauli_families import MODES, pauli_words

ROOT=Path(__file__).resolve().parent

def pauli_actions(words):
    n=len(words[0])
    indices=np.arange(2**n)
    flips=[]
    phases=[]
    for word in words:
        mask_x=int("".join("1" if w in "XY" else "0" for w in word),2)
        mask_z=int("".join("1" if w in "YZ" else "0" for w in word),2)
        flips.append(indices ^ mask_x)
        phases.append([(1j**word.count("Y"))*(-1)**((int(b)&mask_z).bit_count()) for b in indices])
    return np.array(flips),np.array(phases)

def physical(v,actions):
    flips,phases=actions
    # E|b> = phase[b]|b xor mask>. Each gather uses the input state's phase.
    ev=v[flips]*np.take_along_axis(phases,flips,axis=1)[:,:,None]
    k=v.shape[1]
    b=v.conj().T @ ev
    coeff=b.trace(axis1=1,axis2=2).real/k
    return dict(s=float(coeff@coeff),kl=float(np.max(abs(b-coeff[:,None,None]*np.eye(k)))),
                orth=float(np.max(abs(v.conj().T@v-np.eye(k)))))

def generator_maps(n,mode):
    ids=np.arange(2**n)
    if mode=="unconstrained":
        return []
    if mode.startswith("cyclic"):
        return [((ids<<1)&(2**n-1))|(ids>>(n-1))]
    maps=[]
    for bit in range(n-1):
        change=((ids>>bit)^(ids>>(bit+1)))&1
        maps.append(ids^(change<<bit)^(change<<(bit+1)))
    return maps

def check_symmetry(v,n,mode,generators):
    errors=[0.]
    for perm in generators:
        gv=v[perm]
        if mode.endswith("basis"):
            errors.append(float(np.max(abs(gv-v))))
        else:
            errors.append(float(np.max(abs(gv@gv.conj().T-v@v.conj().T))))
    return max(errors)

def check_charge(v,n,name):
    occupancy=list(map(int,name.split(",")))
    shift=generator_maps(n,"cyclic_projector")[0]
    w=v.copy()
    measured=np.zeros(n,complex)
    for j in range(n):
        overlaps=np.vdot(v,w)
        measured+=np.exp(-2j*np.pi*np.arange(n)*j/n)*overlaps/n
        w=w[shift]
    if np.max(abs(measured-occupancy))>2e-6:
        raise ValueError(f"Incorrect cyclic sector label {name}, measured {measured}")

def verify_case(case,table,root):
    folder=root/case.name
    d=json.loads((folder/"trials.json").read_text())
    if d["paulis"]!=list(pauli_words(case.n,case.family)) or len(set(d["paulis"]))!=len(d["paulis"]):
        raise ValueError("Error tuple mismatch")
    actions=pauli_actions(d["paulis"])
    all_scores={m:[] for m in d["modes"]}
    sector_scores={}
    stats=[]
    max_error=0.
    for name,key in [("frames","trials"),("extrema_frames","extrema")]:
        tracking=d if key=="trials" else json.loads((folder/(key+".json")).read_text())
        with np.load(folder/(name+".npz"),allow_pickle=False) as archive:
            used=set()
            def check(k,mode):
                nonlocal max_error
                v=archive[k]
                if v.shape!=(2**case.n,case.k) or not np.isfinite(v).all():
                    raise ValueError(f"Invalid witness {k}")
                metrics=physical(v,actions)
                sym=check_symmetry(v,case.n,mode,generator_maps(case.n,mode))
                err=max(metrics["orth"],metrics["kl"],sym)
                max_error=max(max_error,err)
                if err>2.00001e-8:
                    raise ValueError(f"Invalid witness {k}, {metrics}, symmetry {sym}")
                used.add(k)
                all_scores[mode].append((metrics["s"],name+"/"+k))
                return metrics["s"]
            for item in tracking["trials"]:
                mode=item["mode"]
                if not item["accepted"]:
                    continue
                k=item["frame"]
                value=check(k,mode)
                if abs(value-item["s"])>5e-11:
                    raise ValueError("Score mismatch")
                target=item.get("target_s")
                if target is not None and abs(value-target)>2.00001e-6:
                    raise ValueError("Target miss")
                if mode.startswith("cyclic") and item["allocation"]!="explicit construction":
                    check_charge(archive[k],case.n,item["allocation"])
                sector_scores.setdefault((mode,item["allocation"]),[]).append(value)
            if key=="trials":
                for mode,r in d["modes"].items():
                    for t,k in zip(r["targets_s"],r["target_frames"],strict=True):
                        if k is not None:
                            value=check(k,mode)
                            if t is not None and abs(value-t)>2.00001e-6:
                                raise ValueError("Cross-mode target miss")
            if used!=set(archive.files):
                raise ValueError("Unreferenced or missing frames")
    for mode,allowed in zip(MODES,case.published):
        r=d["modes"][mode]
        scores=all_scores[mode]
        lo=min(scores) if scores else (None,None)
        hi=max(scores) if scores else (None,None)
        hits=sum(k is not None for k in r["target_frames"])
        if not allowed:
            status="no feasible frame found" if not scores else "witness in a printed empty cell"
        elif hits!=len(r["targets_s"]):
            status="missing printed-range targets"
        elif lo[0]<allowed[0]-.005001 or hi[0]>allowed[1]+.005001:
            status="witness outside printed rounding"
        else:
            status="printed targets attained"
        stats.append(dict(case=case.name,mode=mode,printed_s_lower=allowed[0] if allowed else None,
                          printed_s_upper=allowed[1] if allowed else None,
                          targets_hit=hits if allowed else None,targets_tested=len(r["targets_s"]) if allowed else None,
                          observed_s_lower=lo[0],observed_s_upper=hi[0],lower_witness=lo[1],
                          upper_witness=hi[1],status=status))
    print(table,case.name,"checked; largest matrix-entry residual",f"{max_error:.2g}")
    sector_rows=[]
    for mode,r in d["modes"].items():
        for allocation in r["allocations"]:
            values=sector_scores.get((mode,allocation),[])
            sector_rows.append(dict(case=case.name,mode=mode,allocation=allocation,
                                    accepted_witnesses=len(values),observed_s_lower=min(values,default=None),
                                    observed_s_upper=max(values,default=None)))
    return stats,sector_rows

def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def verify_extended_grid(root):
    folder=root/"5_2_d2"
    d=json.loads((folder/"revised_grid.json").read_text())
    actions=pauli_actions(pauli_words(5,"d2"))
    gens=generator_maps(5,"cyclic_projector")
    targets=[]
    with np.load(folder/"revised_grid_frames.npz",allow_pickle=False) as frames:
        for row in d["trials"]:
            v=frames[row["frame"]]
            m=physical(v,actions)
            err=check_symmetry(v,5,"cyclic_projector",gens)
            check_charge(v,5,d["allocation"])
            targets.append(row["target_s"])
            if (not np.isfinite(v).all() or max(m["kl"],m["orth"],err)>2.00001e-8
                    or abs(m["s"]-row["target_s"])>2.00001e-6 or abs(m["s"]-row["s"])>5e-11):
                raise ValueError("Invalid extended-grid frame")
        if set(frames.files)!={r["frame"] for r in d["trials"]}:
            raise ValueError("Extended-grid frame index mismatch")
    if len(set(targets))!=36 or min(targets)!=0 or abs(max(targets)-d["highest_s"])>1e-10:
        raise ValueError("Incomplete extended grid")

def write_table(root,table,cases,records):
    def number(v):
        return f"{math.sqrt(max(0,v)):.6f}".rstrip("0").rstrip(".")
    lines=[f"# Table {table} numerical replay","",
           "Values are scalar signature norms, rounded to six decimal places. Brackets give the smallest and largest validated values found. A dash marks a search with no accepted frame. The CSV files retain full precision in squared units and identify the endpoint witnesses.",""]
    modes=MODES[:len(cases[0].published)]
    lines.append("| Case | "+" | ".join(m.replace("_"," ") for m in modes)+" |")
    lines.append("| "+" | ".join(["---"]*(len(modes)+1))+" |")
    for case in cases:
        cells=[]
        for row in records:
            if row["case"]!=case.name:
                continue
            if row["observed_s_lower"] is None:
                cells.append("–")
            else:
                a,b=map(number,(row["observed_s_lower"],row["observed_s_upper"]))
                cells.append(a if a==b else f"[{a}, {b}]")
        lines.append("| "+case.name.replace("_"," ")+" | "+" | ".join(cells)+" |")
    (root/"table.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":
    from cases import TABLE_III, TABLE_IV
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",choices=["III","IV"])
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    rows=TABLE_III if args.table=="III" else TABLE_IV
    root=args.out or ROOT/f"table_{args.table}"/"results"
    cells,sectors=[],[]
    with threadpool_limits(limits=1):
        for row in rows:
            a,b=verify_case(row,args.table,root)
            cells.extend(a)
            sectors.extend(b)
        if args.table=="IV":
            verify_extended_grid(root)
    write_csv(root/"cells.csv",cells)
    write_csv(root/"sectors.csv",sectors)
    write_table(root,args.table,rows,cells)
