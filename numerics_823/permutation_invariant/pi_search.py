"""Search rank-two distance-three PI codes in the nine-dimensional Dicke space."""

import argparse
from pi_model import Eval, full_check, pack, unpack, n
from pathlib import Path
from math import sqrt
import json
import time
import numpy as np
from scipy import optimize as so

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="Fresh directory to create")
parser.add_argument("--seed", type=int, default=7819)
parser.add_argument("--starts", type=int, default=300)
args = parser.parse_args()
root = args.out
root.mkdir(parents=True, exist_ok=False)
seed = args.seed
rng = np.random.default_rng(seed)
best = 0.0
vals = {}
T = time.monotonic()
np.seterr(over="ignore", invalid="ignore")
bad_start = 0
for it in range(args.starts):
    X0 = np.linalg.qr(rng.normal(size=(n + 1, 2)) + 1j * rng.normal(size=(n + 1, 2)))[0]
    if it < 4:
        X0 *= 0.005
        if it % 2 == 0:
            for k, l, v in [
                (0, 0, sqrt(0.3)),
                (5, 0, sqrt(0.7)),
                (2, 1, -sqrt(0.7)),
                (7, 1, sqrt(0.3)),
            ]:
                X0[k, l] += v
        else:
            for k, l, v in [
                (0, 0, 0.5),
                (4, 0, 0.7071),
                (8, 0, 0.5),
                (2, 1, 0.7071),
                (6, 1, 0.7071),
            ]:
                X0[k, l] += v
        X0 = np.linalg.qr(X0)[0]
    e = Eval()
    r = so.least_squares(
        e.co, pack(X0), jac=e.cj, max_nfev=190, ftol=5e-14, xtol=5e-14, gtol=5e-14
    )
    f = e.f(r.x)
    res0 = max(abs(e.co(r.x)))
    if res0 > 1e-7:
        bad_start += 1
        if it < 4:
            print("unfeasible start", it, res0, flush=True)
        continue
    if it < 4:
        print("initial", it, -f, res0, flush=True)
    r2 = so.minimize(
        e.f,
        r.x,
        jac=e.j,
        constraints=[dict(type="eq", fun=e.co, jac=e.cj)],
        method="SLSQP",
        options=dict(maxiter=180, ftol=8e-13),
    )
    score = -r2.fun
    err = max(abs(e.co(r2.x)))
    key = str(round(score, 6))
    if err < 1e-7:
        vals[key] = vals.get(key, 0) + 1
        if score > best + 2e-8:
            X = unpack(r2.x)
            F, A, er = full_check(X)
            print("new best", it, score, err, A, er, r2.message, flush=True)
            np.savez(root / f"best_{seed}.npz", frame=F, dicke=X, A=A, max_kl=er)
            (root / f"best_{seed}.json").write_text(
                json.dumps(
                    dict(iteration=it, score=score, A=A, max_kl=er, seed=seed), indent=2
                )
            )
            best = score
    if it % 20 == 0:
        print("status", it, vals, time.monotonic() - T, flush=True)
summary = dict(
    seed=seed,
    starts=args.starts,
    corrected_starts=args.starts - bad_start,
    accepted=sum(vals.values()),
    by_value=vals,
)
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
print("final", summary, flush=True)
