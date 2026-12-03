"""Optimize minima and maxima of s on complex permutation-invariant ((9,2,3)) frames."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

from pi_model import Eval, full_check, pack, unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=120)
    parser.add_argument("--seed", type=int, default=9237819)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    extremes = {"min": np.inf, "max": -np.inf}
    rng = np.random.default_rng(args.seed)
    for start in range(args.starts):
        frame = np.linalg.qr(rng.normal(size=(10, 2)) + 1j*rng.normal(size=(10, 2)))[0]
        model = Eval()
        fit = least_squares(model.co, pack(frame), jac=model.cj, max_nfev=280,
                            ftol=2e-14, xtol=2e-14, gtol=2e-14)
        initial_kl = float(max(abs(model.co(fit.x))))
        for name, sign in [("min", -1), ("max", 1)]:
            if initial_kl > 2e-8:
                records.append(dict(start=start, kind=name, initial_residual=initial_kl, accepted=False))
                continue
            result = minimize(lambda x: sign*model.f(x)/20, fit.x, jac=lambda x: sign*model.j(x)/20,
                              bounds=[(-1.,1.)]*len(fit.x),
                              constraints=[dict(type="eq", fun=model.co, jac=model.cj)],
                              method="SLSQP", options=dict(ftol=4e-13, maxiter=300))
            res = float(max(abs(model.co(result.x))))
            s = float(-model.f(result.x))
            accepted = bool(res < 2e-10 and abs(s)<60)
            records.append(dict(start=start, kind=name, initial_residual=initial_kl, s=s,
                                reduced_residual=res, accepted=accepted,
                                iterations=int(result.nit), optimizer_status=result.message))
            improved = (s - extremes[name])*sign > 1e-10
            if accepted and improved:
                dicke = unpack(result.x)
                physical, A, kl = full_check(dicke)
                extremes[name] = s
                np.savez_compressed(args.out/f"pi_{name}_923.npz", frame=physical, dicke=dicke,
                                    A=A, s=s, full_kl=kl)
                print(name, start, s, A, kl, flush=True)
    doc = dict(seed=args.seed, starts=args.starts, records=records)
    (args.out/"pi_extrema_923.json").write_text(json.dumps(doc, indent=2)+"\n")
    print("Accepted by objective", {name:sum(r["kind"]==name and r["accepted"] for r in records)
                                     for name in extremes}, extremes)


if __name__ == "__main__":
    main()
