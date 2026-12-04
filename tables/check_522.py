"""Verify the largest saved cyclic-projector witness for (5,2,2) and scan up to it."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from cases import TABLE_IV,pauli_words
from extrema import coordinates
from search import operators,branches,run_trial,seed_for,accepted
from verify_frames import physical,pauli_actions,generator_maps,check_symmetry

def main(results):
    case=next(r for r in TABLE_IV if r.name=="5_2_d2")
    folder=results/case.name
    mode="cyclic_projector"
    runs=json.loads((folder/"extrema.json").read_text())["trials"]
    winner=max((r for r in runs if r["mode"]==mode and r["accepted"]),key=lambda r:r["s"])
    with np.load(folder/"extrema_frames.npz",allow_pickle=False) as z:
        top=z[winner["frame"]]
    b=next(b for b in branches(case,mode) if b.name==winner["allocation"])
    actions=pauli_actions(pauli_words(5,"d2"))
    gens=generator_maps(5,mode)
    ops=operators(5,"d2")
    measured=physical(top,actions)
    se=check_symmetry(top,5,mode,gens)
    if not accepted(measured,None) or se>2e-8:
        raise ValueError("Endpoint frame failed physical validation")
    x=coordinates(b,top)
    grid=np.unique(np.r_[np.linspace(0,measured["s"],33),.64,.645,.65])[::-1]
    frames={}
    trace=[]
    for j,t in enumerate(grid):
        for attempt in range(12):
            seed=seed_for("522-continuation",j,attempt)
            if j==0:
                v=top
                new_x=x
            else:
                _,v,new_x=run_trial(b,ops,float(t),seed,x if attempt==0 else None)
            m=physical(v,actions)
            err=check_symmetry(v,5,mode,gens)
            if accepted(m,t) and err<=2e-8:
                key=f"v{j:03d}"
                frames[key]=v
                trace.append(dict(target_s=float(t),**m,symmetry_error=err,frame=key,attempt=attempt,seed=seed))
                x=new_x
                break
        else:
            raise RuntimeError(f"Target {t} missed")
    summary=dict(allocation=b.name,source_archive="extrema_frames.npz",source_key=winner["frame"],
                 highest_s=measured["s"],highest_lambda=float(np.sqrt(measured["s"])),
                 endpoint_orth=measured["orth"],endpoint_kl=measured["kl"],endpoint_symmetry=se,
                 trials=trace)
    (folder/"revised_grid.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(folder/"revised_grid_frames.npz",**frames)
    print(len(trace),"verified targets. Highest lambda =",summary["highest_lambda"],"s =",measured["s"])

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"table_IV"/"results")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out)
