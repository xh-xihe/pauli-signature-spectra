# Eight-qubit distance-three signature spectrum

Eight-qubit rank-two codes attain **every squared signature from zero through `s_high`**, where **9.863213184099290 ≤ `s_high` ≤ 9.863213184099300**. In norm units, this gives every `λ*` from zero through approximately **3.14057529508517**. A closed-form construction reaches `68/7`, and a certified continuous family connects the code there to the code at `s_high`. The exact minimum is zero. The global maximum remains open. [Proof of the certified family](permutation_invariant/pi_family_proof.md)

## Conventions

A frame `V` is a complex 256-by-2 matrix with orthonormal columns. For each of the 24 weight-one and 252 weight-two Hermitian Paulis `E`, detection requires `V† E V = α_E I₂`, where `α_E = Tr(V† E V)/2`. The sum of `α_E²` at weight one is `A1`, and the sum at weight two is `A2`. All search targets and interval endpoints below use **squared** units `s = A1 + A2`. Taking the square root converts to the signature norm `λ*`.

## Exact results

The three constructions in [families.py](families.py) cover overlapping intervals. Their union proves scalar attainability throughout `[0, 68/7]`. Different constructions can supply a given value in an overlap.

| Eight-qubit construction | Attained values of `s` |
| --- | --- |
| A Steane code with an extra qubit labeling two orthogonal error sectors | `[0, 1]` |
| A seven-qubit cyclic code tensored with a fixed pure qubit | `[1, 8]` |
| A phase deformation of an eight-qubit Dicke code | `[348/49, 68/7]` |

The cyclic construction uses the seven-qubit family of Du et al. The Dicke construction starts from the Aydin–Alekseyev–Barg code with parameters `(g,m,δ,ε) = (2,1,3,−1)`. Its deformation gives `s = 68/7 − (128/49) sin²(θ/2)` for `0 ≤ θ ≤ π`. [Du et al.](https://arxiv.org/abs/2410.07983) · [Aydin, Alekseyev and Barg](https://quantum-journal.org/papers/q-2024-04-30-1321/)

From the Dicke code at `68/7`, a fourth family reaches `s_high`. Its two codewords have support on even and odd Dicke weights. Fourteen quadratic equations enforce normalization, equality of the logical two-qubit reduced states, and vanishing of the cross reductions. With one real amplitude used as a parameter, an exact rational calculation verifies existence and uniqueness of a solution near a linear interpolant on each of 190 parameter intervals. Uniqueness makes the solutions agree at adjoining endpoints. The signature varies continuously, so the family attains every value between its two certified anchors. [Proof](permutation_invariant/pi_family_proof.md) · [Family verifier and evaluator](permutation_invariant/pi_family.py) · [Interpolation nodes](results/pi_family_nodes.json)

The same calculation bounds a three-qubit matrix element between the two logical words strictly away from zero. Each code on this upper family therefore has distance exactly three. [Family verifier](permutation_invariant/pi_family.py)

The high anchor also has a separate rational certificate for its squared signature. Its enclosure specifies the digits quoted above. [Point certificate](permutation_invariant/pi_certificate.py) · [Certificate output](results/certificate.txt)

## Numerical evidence

- **Unrestricted optimization.** All 54 maximization trials reached `s = 9.863213` to six decimal places. The three groups of 18 began from independent complex Haar frames, perturbations of the permutation-invariant candidate, and perturbations of the analytic families. In a separate two-start search at each of 25 prescribed targets, both starts hit all 19 tested positive values from 0.25 through 9.86. Both missed zero, which the analytic construction attains, and all five tested targets from 9.865 through 10.32. Acceptance required the largest compression residual, frame orthogonality error, and any prescribed target error each to be below `1e−8`. [Trial records](results/unrestricted.json) · [Frames in trial order](results/unrestricted_frames.npz)
- **Unrestricted continuation.** Starting from the best frame, a predictor–corrector sweep saved 170 neighboring frames down to `s = 0.0098201706563`. The largest compression residual was `6.56e−13` and the smallest adjacent principal overlap was `0.96256`. The next requested value, `s ≈ 0.00629207`, failed the continuation tolerance. The zero endpoint comes from the analytic construction. [Continuation records, including the failed step](results/continuation.json) · [Frames](results/continuation_frames.npz)
- **Permutation-invariant search and continuation.** Of 300 starts in the nine-dimensional Dicke basis, 282 passed the constrained optimizer's acceptance threshold and 279 reached the same six-decimal best value. An independent continuation within this sector saved 87 frames between the best candidate and the Dicke code at `68/7`, including 33 prescribed intermediate targets. The maximum full-space residual was `2.89e−15` and the minimum adjacent principal overlap was `0.99994034`. These are finite samples of the upper branch. [Search log](results/pi_search.log) · [Continuation statistics](results/pi_path.json) · [Frames, labels and residuals](results/pi_path.npz)
- **Full-space check at the best frame.** A second implementation ran 70 unrestricted complex starts. Of the 42 passing its `1e−8` real-coordinate residual threshold, 14 reached `s > 9.86320`, including independent complex Haar starts. At the best frame, the Hessian of the constrained objective on the 521-dimensional real linearized constraint kernel has 493 negative directions. Its 28 numerical zero modes coincide with local physical rotations and logical basis changes. The strictly negative eigenvalue closest to zero is `−3.01865527`. This is numerical evidence for a local maximum modulo these symmetries. [Hessian report](results/endpoint_hessian.json) · [Independent implementation, witnesses and records](results/independent_audit.zip)

The summary and plot show the two parts of the proven interval alongside the numerical samples. The saved endpoint frames give the two codewords in the computational basis. The high frame has `A1 ≈ 0.2630111198366` and `A2 ≈ 9.6002020642627`. [Results summary](results/summary.json) · [Range plot](results/range.png) · [Zero endpoint](results/lower_endpoint.npz) · [High endpoint](results/upper_endpoint.npz)

## Reproduction

Run the commands below from this directory using Python 3.10 or later with NumPy, SciPy, Numba and SymPy. The archived run used Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1 and Numba 0.60.0. The independent audit also uses threadpoolctl. The first command verifies the saved unrestricted frames. The second uses exact arithmetic to verify the entire upper family and its two anchors.

```sh
python run_search.py --check --out results
python permutation_invariant/pi_family.py --verify
```

These commands reproduce the searches and continuations in fresh directories on macOS or Linux.

```sh
out=$(mktemp -d)
python run_search.py --out "$out/unrestricted" --jobs 4
python trace_unrestricted.py --out "$out/continuation"
python permutation_invariant/pi_search.py "$out/pi_search" --seed 7819 --starts 300
python permutation_invariant/pi_trace.py results/upper_endpoint.npz "$out/pi_path"
```

The unrestricted search uses seed `8232026 + trial_index`. Its continuation uses seed `823888`. The permutation-invariant trace starts from the archived Dicke frame and follows a direction fixed by the constraint Jacobian. In the trial and continuation archives, `frames[i]` is the physical frame for JSON row `i`. In `pi_path.npz`, `frame[i]` and `dicke[i]` are the same code in the computational and normalized Dicke bases. Numerical solver paths and iteration counts can vary with SciPy and BLAS versions.

Run `python summarize.py` to verify the two saved numerical continuations and regenerate the summary and range plot. Plotting uses Matplotlib.

## Getting the two codewords at a prescribed value

Use `from families import exact_frame` and `V = exact_frame(s)` for `0 ≤ s ≤ 68/7`. The columns `V[:, 0]` and `V[:, 1]` are the two eight-qubit codewords in computational-basis order.

For `68/7 ≤ s ≤ s_high`, use the floating-point evaluator for the certified family. The following command finds a family parameter that achieves the target squared signature and writes the two physical codewords to an NPZ file.

```sh
python permutation_invariant/pi_family.py --s 9.812345 --out example.npz
```

The output `frame` contains the two computational-basis codewords, and `dicke` contains their coefficients in normalized Dicke states of weights 0 through 8. To specify the family parameter directly, use `--t` in place of `--s`. The parameter is `t = −Im(z₇)`, where `z₇` is the amplitude of each weight-seven computational-basis string in the odd logical word. The high anchor is at `t = 0`, and the Dicke anchor is at `t ≈ 0.189569843250938`. An independently generated frame at the same target is archived. [Numerical continuation example at 9.812345](results/code_9.812345.npz)
