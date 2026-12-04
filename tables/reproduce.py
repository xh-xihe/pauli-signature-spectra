"""Reproduce selected Table III/IV rows. See README.md for the acceptance criteria."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from cases import TABLE_III, TABLE_IV, MODES, pauli_words, search_limits
from search import operators, validate, symmetry_error, branches, seed_for, run_trial, accepted, KL_TOL
from table_IV.constructions import analytical_frame

def targets(limits):
    if limits is None:
        return [None]
    left,right = limits
    return list(dict.fromkeys([left,right,*np.linspace(left,right,9)[1:-1].tolist()]))

def ordering(b, case, mode):
    if "," not in b.name:
        return (0,)
    ranks = list(map(int,b.name.split(",")))
    preferred = (case.n==5 and mode=="cyclic_projector"
                 and ((case.k==3 and ranks==[1,1,0,0,1])
                      or (case.k==2 and ranks==[0,1,0,0,1])))
    return (not preferred, ranks[0]!=case.k, -sum(r>0 for r in ranks),b.name)

def solve(case, table, out, restarts):
    folder = out / case.name
    folder.mkdir(parents=True,exist_ok=True)
    frames, records, sections = {}, [], {}
    ops = operators(case.n,case.family)
    def save_witness(v):
        key = f"v{len(frames):04d}"
        frames[key] = v.copy()
        return key
    for mode,printed in zip(MODES,case.published):
        limits = search_limits(case,mode,printed)
        required = targets(limits)
        sector_list = sorted(branches(case,mode),key=lambda b:ordering(b,case,mode))
        sector_names = [b.name for b in sector_list]
        matched = {}
        if table=="IV":
            for target in required:
                v=analytical_frame(case,mode,target)
                if v is not None:
                    metrics=validate(v,ops)
                    if not accepted(metrics,target) or symmetry_error(v,mode,case.n)>KL_TOL:
                        raise RuntimeError(f"Invalid construction for {case.name}, {target}")
                    matched[target]=save_witness(v)
                    records.append(dict(mode=mode,allocation="explicit construction",target_s=target,
                                        seed=None,start="formula",**metrics,symmetry_error=0.,
                                        accepted=True,frame=matched[target]))
        # A previous physical frame can serve several nested symmetry requirements.
        if table=="IV":
            for target in required:
                for key, v in frames.items():
                    if accepted(validate(v,ops),target) and symmetry_error(v,mode,case.n)<=KL_TOL:
                        matched[target]=key
                        break
        probes = []
        if limits is not None:
            lo,hi=limits
            if lo > .015:
                probes.append(max(0.,lo-.015))
            probes.append(hi+.015)
        for b in sector_list:
            if table=="III":
                goals = list(dict.fromkeys([None, *required, *probes]))
            else:
                goals = [t for t in required if t not in matched]
                if mode=="unconstrained" or (mode=="cyclic_projector" and case.name=="5_3_d2" and b.name=="1,1,0,0,1"):
                    goals += probes
            if not goals:
                continue
            warm = None
            for t in goals:
                for i in range(restarts):
                    seed = seed_for(table,case.name,mode,b.name,t,i)
                    metrics, v, x = run_trial(b,ops,t,seed,warm if i==0 else None)
                    se = symmetry_error(v,mode,case.n) if accepted(metrics,t) else None
                    ok = se is not None and se<=KL_TOL
                    item=dict(mode=mode,allocation=b.name,target_s=t,seed=seed,
                              start="previous" if i==0 and warm is not None else "random",
                              **metrics,symmetry_error=se,accepted=bool(ok))
                    if ok:
                        item["frame"]=save_witness(v)
                        if t in required:
                            matched[t]=item["frame"]
                        warm=x
                    records.append(item)
                    if ok:
                        break
        sections[mode]=dict(printed_s=printed,targets_s=required,allocations=sector_names,
                             target_frames=[matched.get(t) for t in required])
    header=dict(case=case.name,n=case.n,K=case.k,paulis=pauli_words(case.n,case.family),
                restarts=restarts,units="s = (lambda*)^2",modes=sections, trials=records)
    (folder/"trials.json").write_text(json.dumps(header,indent=1,allow_nan=False)+"\n",encoding="utf-8")
    np.savez_compressed(folder/"frames.npz",**frames)
    print(case.name, len(records),"trials,",len(frames),"frames",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",choices=["III","IV"])
    parser.add_argument("--row",nargs="+")
    parser.add_argument("--restarts",type=int,default=4)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    rows = TABLE_III if args.table=="III" else TABLE_IV
    folder=args.out or Path(__file__).resolve().parent/f"table_{args.table}"/"results"
    if args.row and set(args.row)-{r.name for r in rows}:
        parser.error("Unknown table row")
    with threadpool_limits(limits=1):
        for row in rows:
            if not args.row or row.name in args.row:
                solve(row,args.table,folder,args.restarts)
