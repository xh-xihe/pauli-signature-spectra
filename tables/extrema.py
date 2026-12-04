"""Search for extrema using free minimization and maximization of the score."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from pauli_families import MODES
from search import KL_TOL, branches, seed_for, run_trial, accepted, operators, validate, symmetry_error, polish

def coordinates(branch, v):
    parts=[]
    off=0
    for block in branch.blocks:
        sub=0
        for b in block.copies:
            sub=sub+b.conj().T @ v[:,off:off+block.rank]
            off+=block.rank
        parts.append((sub/len(block.copies)).ravel())
    x=np.ascontiguousarray(np.concatenate(parts),dtype=np.complex128).view(float)
    return x if np.max(abs(branch.expand(x)-v))<1e-6 else None

def free_endpoint(branch, ops, x, direction):
    k=branch.k
    eye=np.eye(k)
    mu=100.
    dual=np.zeros((len(ops)+1,k,k),complex)
    def terms(z):
        v=branch.expand(z)
        ev=ops @ v
        comp=v.conj().T @ ev
        a=comp.trace(axis1=1,axis2=2).real/k
        eq=np.concatenate([(v.conj().T@v-eye)[None],comp-a[:,None,None]*eye])
        return v,ev,a,eq
    def loss(z):
        v,ev,a,eq=terms(z)
        coeff=dual+mu*eq
        grad=2*(v@coeff[0]+(ev@coeff[1:]).sum(axis=0))
        grad+=(4*direction/k)*(a[:,None,None]*ev).sum(axis=0)
        val=direction*(a@a)+np.vdot(dual,eq).real+mu/2*np.vdot(eq,eq).real
        return val,branch.adjoint(grad)
    for mu in (100.,500.,2500.,12500.,62500.):
        fit=minimize(loss,x,jac=True,method="L-BFGS-B",
                     options=dict(maxiter=150,ftol=1e-15,gtol=8e-10,maxcor=12))
        x=fit.x
        eq=terms(x)[-1]
        dual+=mu*eq
        if np.max(abs(eq))<5e-10:
            break
    if np.max(abs(eq))<.03:
        x=polish(branch,ops,x,None)
    return branch.expand(x)

def explore(case, folder, repeats):
    existing=json.loads((folder/"trials.json").read_text())
    frames={}
    trials=[]
    ops=operators(case.n,case.family)
    with np.load(folder/"frames.npz",allow_pickle=False) as archive:
        inputs={k:archive[k] for k in archive}
    for mode in list(MODES)[:len(case.probe_ranges_s)]:
        for b in branches(case,mode):
            previous=[item["frame"] for item in existing["trials"]
                      if item["accepted"] and item["mode"]==mode and item["allocation"]==b.name]
            previous.extend(key for key in existing["modes"][mode]["target_frames"] if key is not None)
            initial={}
            for key in dict.fromkeys(previous):
                x=coordinates(b,inputs[key])
                if x is not None:
                    initial[key]=x
            for i in range(repeats):
                seed=seed_for("blind",case.name,mode,b.name,i)
                scores,v,x=run_trial(b,ops,None,seed)
                ok=bool(accepted(scores,None) and symmetry_error(v,mode,case.n)<=KL_TOL)
                rec=dict(mode=mode,allocation=b.name,operation="feasibility",seed=seed,
                         accepted=ok,**scores)
                if ok:
                    key=f"v{len(frames):04d}"
                    frames[key]=v
                    rec["frame"]=key
                    initial["blind"+str(i)]=x
                trials.append(rec)
            if not initial:
                continue
            for sign,operation in [(1,"min"),(-1,"max")]:
                ranked=sorted(initial,key=lambda k:sign*validate(b.expand(initial[k]),ops)["s"])
                starts=[ranked[0], *[k for k in ranked[1:] if k.startswith("blind")][:min(repeats,4)]]
                for name in starts:
                    v=free_endpoint(b,ops,initial[name],sign)
                    scores=validate(v,ops)
                    se=symmetry_error(v,mode,case.n)
                    ok=bool(accepted(scores,None) and se<=KL_TOL)
                    rec=dict(mode=mode,allocation=b.name,operation=operation,start=name,
                             accepted=ok,symmetry_error=se,**scores)
                    if ok:
                        key=f"v{len(frames):04d}"
                        frames[key]=v
                        rec["frame"]=key
                    trials.append(rec)
    (folder/"extrema.json").write_text(json.dumps(dict(random_starts=repeats,trials=trials),
                                                  indent=1,allow_nan=False)+"\n",encoding="utf-8")
    np.savez_compressed(folder/"extrema_frames.npz",**frames)
    print(case.name,len(trials),"free search trials",flush=True)

if __name__=="__main__":
    from cases import TABLE_III, TABLE_IV
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",choices=["III","IV"])
    parser.add_argument("--row",nargs="+")
    parser.add_argument("--restarts",type=int,default=4)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    rows=TABLE_III if args.table=="III" else TABLE_IV
    folder=args.out or Path(__file__).resolve().parent/f"table_{args.table}"/"results"
    if args.row and set(args.row)-{r.name for r in rows}:
        parser.error("Unknown table row")
    with threadpool_limits(limits=1):
        for case in rows:
            if not args.row or case.name in args.row:
                explore(case,folder/case.name,args.restarts)
