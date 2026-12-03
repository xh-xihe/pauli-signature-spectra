"""Follow the PI branch from a supplied Dicke frame; use a fresh output directory."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import linalg, optimize
from pi_model import Eval, pack, unpack, pack_batch, full_check, B, J

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "seed", type=Path, help='NPZ containing the 9 by 2 Dicke frame under "dicke"'
)
parser.add_argument("out", type=Path, help="New directory for output")
parser.add_argument(
    "--target", type=float, action="append",
    help="Squared signature above 68/7 and below the starting score. Repeat for multiple codes.",
)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
X = np.load(args.seed)["dicke"]
E = Eval()
spin = J / 2


def direction(x):
    X = unpack(x)
    gauges = pack_batch(np.concatenate([1j * X[None, :, :] @ B, 1j * spin @ X]))
    gauges /= np.linalg.norm(gauges, axis=1)[:, None]
    v = linalg.svd(np.r_[E.cj(x), gauges], full_matrices=True)[2][-1]
    return gauges, v


def step(origin, v, gauges, h):
    if abs(h) < 1e-14:
        return origin
    plane = np.r_[gauges, v[None, :]]
    predicted = origin + h * v

    def eq(x):
        return np.r_[E.co(x), plane @ (x - predicted)]

    def jac(x):
        return np.r_[E.cj(x), plane]

    result = optimize.root(eq, predicted, jac=jac, tol=1e-11)
    if (
        max(abs(eq(result.x))) > 5e-12
        or np.linalg.norm(result.x - origin) > 1.15 * abs(h) + 1e-10
    ):
        result = optimize.least_squares(
            eq, predicted, jac=jac, xtol=1e-15, gtol=1e-15, ftol=1e-15, max_nfev=150
        )
        if (
            max(abs(eq(result.x))) > 1e-11
            or np.linalg.norm(result.x - origin) > 1.15 * abs(h) + 1e-10
        ):
            raise RuntimeError(
                f"Pseudoarclength failure at h={h}, residual={max(abs(eq(result.x)))}."
            )
    return result.x


def mean_spin(x):
    w = unpack(x)
    return np.einsum("ir,kij,jr->k", w.conj(), spin, w).real / 2


def align_aab(x):
    w = unpack(x)
    c = np.array(
        [
            [np.trace(w.conj().T @ (s @ t + t @ s) @ w).real / 4 for s in spin]
            for t in spin
        ]
    )
    axial = linalg.eigh(c)[1][:, -1]
    rot = linalg.expm(1j * np.arccos(np.clip(axial[2], -1, 1)) * spin[1]) @ linalg.expm(
        1j * np.arctan2(axial[1], axial[0]) * spin[2]
    )
    p = rot @ w @ w.conj().T @ rot.conj().T
    rot = linalg.expm(1j * np.angle(p[6, 0]) * spin[2] / 6) @ rot
    aab = np.zeros((9, 2), complex)
    aab[[0, 6], 0] = np.sqrt([1 / 3, 2 / 3])
    aab[[2, 8], 1] = [np.sqrt(2 / 3), -np.sqrt(1 / 3)]
    endpoint = rot.conj().T @ aab
    u, s, v = linalg.svd(endpoint.conj().T @ w)
    return endpoint @ u @ v, s


initial = pack(X)
x = initial.copy()
previous_v = None
targets = list(np.arange(9.85, 9.715, -0.005)) + [
    9.716,
    9.715,
    9.7145,
    9.7143,
    68 / 7 + 1e-7,
    68 / 7 + 1e-10,
]
targets = sorted(set(float(i) for i in targets if 68 / 7 < i < -E.f(x)), reverse=True)
if args.target:
    if any(not (68 / 7 < score < -E.f(x)) for score in args.target):
        parser.error("each --target must be above 68/7 and below the starting score")
    targets = sorted(set(args.target), reverse=True)
states = [("maximum candidate", x.copy())]
target_frames = {}
h = 0.0125
for k in range(180):
    g, v = direction(x)
    if previous_v is not None and v @ previous_v < 0:
        v = -v
    nx = step(x, v, g, h)
    m0 = mean_spin(x)
    m1 = mean_spin(nx)
    crossed = np.dot(m0, m1) < 0
    last = h
    if crossed:
        unit = (m0 - m1) / np.linalg.norm(m0 - m1)
        last = optimize.brentq(
            lambda z: mean_spin(step(x, v, g, z)) @ unit, 0, h, xtol=1e-14
        )
    end = step(x, v, g, last)
    hi = -E.f(x)
    lo = -E.f(end)
    for score in targets:
        if lo < score <= hi and score not in target_frames:
            hs = optimize.brentq(
                lambda z: -E.f(step(x, v, g, z)) - score, 0, last, xtol=5e-14
            )
            q = step(x, v, g, hs)
            target_frames[score] = len(states)
            states.append((f"target {score:.12f}", q))
    states.append(("AAB numerical limit" if crossed else "arclength", end))
    if crossed:
        aab, overlap = align_aab(end)
        delta = np.linalg.norm(unpack(end) - aab)
        states.append(("analytic AAB in aligned basis", pack(aab)))
        break
    previous_v = v
    x = nx
else:
    raise RuntimeError("Did not find the zero-spin crossing")
arr = []
dicke = []
vals = []
fullres = []
labels = []
smallest_overlap = 1
for label, s in states:
    w = unpack(s)
    f, a, err = full_check(w)
    if dicke:
        smallest_overlap = min(
            smallest_overlap, min(linalg.svdvals(dicke[-1].conj().T @ w))
        )
    arr.append(f)
    dicke.append(w)
    fullres.append(err)
    vals.append(a[1] + a[2])
    labels.append(label)
assert len(target_frames) == len(targets)
if args.target:
    for score, index in target_frames.items():
        if fullres[index] > 1e-10 or abs(vals[index] - score) > 1e-10:
            raise RuntimeError(f"Full-space verification failed at target {score}.")
        np.savez_compressed(
            args.out / f"code_{score!r}.npz",
            frame=arr[index], dicke=dicke[index], target=score,
            s=vals[index], residual=fullres[index],
        )
np.savez_compressed(
    args.out / "pi_path.npz",
    frame=arr,
    dicke=dicke,
    labels=labels,
    objective=vals,
    residual=fullres,
)
meta = dict(
    frames=len(states),
    targets=len(targets),
    min_score=min(vals),
    max_score=max(vals),
    full_max_residual=max(fullres),
    adjacent_min_overlap=float(smallest_overlap),
    aab_aligned_overlap=[float(s) for s in overlap],
    aab_aligned_frame_frobenius=float(delta),
    aab_limit_mean_spin_norm=float(np.linalg.norm(mean_spin(end))),
)
(args.out / "pi_path.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
