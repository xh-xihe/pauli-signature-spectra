# Reproducing the numerical tables

From the repository root, run the following in an environment with Python 3.13. The reference run used a fresh PyPI installation on 64-bit Windows with Python 3.13.5, NumPy 2.3.2, SciPy 1.16.0, CPU PyTorch 2.6.0, numqi 0.5.0 and SymPy 1.13.1. Each worker uses one Torch and BLAS thread. The worker count controls elapsed time. Each optimization has its own seed.

```bash
python -m pip install -r tables/search-requirements.txt
python reproduce_tables.py --jobs 4 --out reproduced
```

For a shorter test, use `python reproduce_tables.py --tables III --out example`. The destination starts empty. The command performs the searches, writes measured values and renders each table. The four [reference outputs](from_scratch) are supplied for comparison. The command runs with those outputs removed. It also runs without the earlier target archives, manuscript endpoint list and analytic constructions.

For a single result, pass its JSON file to the same entry point. For example, `python reproduce_tables.py --config configs/IV/r2_n5_K3_dasym.json --out one_row` runs that row in all five symmetry modes. Every result's config is also accepted directly as input. [Configuration index and parameter definitions](../configs/README.md)

To repeat the surrounding population experiment as well, use `python reproduce_tables.py --include-batches --jobs 4 --out full_run`. This also reruns the original random generators on 1,002 unrestricted tuples, 2,000 cyclic tuples, and the two small source batches. Each original batch is saved with a fresh count by outcome. These population runs take substantially longer than the eleven fixed I–II rows.

## Search inputs

| Table | Inputs to the search | Output |
| --- | --- | --- |
| I | The three printed Pauli tuples on three qubits and rank two. Each tuple has a fixed seed and 21 grid points. | Measured endpoints and each grid trial in `row_*.json`. |
| II | The eight printed Pauli tuples on three qubits, rank two, with each codeword in the cyclic +1 sector. Each tuple uses its original batch seed and index. | Feasibility, endpoint residuals and achieved scores for each grid trial. For the last two tuples only the two endpoint targets were hit. |
| III | The four named operator families in `codes/jhrv.py`, rank two. Search the unrestricted space, the cyclic +1 sector and all cyclic-projector rank allocations. | Each of the twelve cells, all sector attempts and the accepted codewords. |
| IV | The fourteen choices of rank, length and error family in `codes/jhrv.py`. Each row has five symmetry modes. Each distinct physical Pauli supplies one signature coordinate. | Each of the seventy cells, all sector attempts, the accepted codewords and seven interior probes per nondegenerate range. |

The [original scripts](../codes/README.md) are preserved alongside the release. The example drivers call the group's PyTorch scans for I and II with an additional orthonormality check. The family driver calls the group's numqi models and branch constructors for III and IV. For the released rerun, it also refines the finite-penalty candidates and independently checks the saved frames. This documents a new, seeded execution of the manuscript's numerical procedure. Original batch settings and historical output files have their own links below.

## Optimizers and numerical settings

All calculations use complex double precision for the codewords. For each monitored Pauli operator the compression is formed as `V.conj().T @ E @ V`. Its normalized trace is the signature coordinate. The score in JSON and CSV is the sum of the squared real coordinates, denoted by `s`. The displayed tables give its square root. A target is recorded as attained only when the measured score and the physical residual pass their respective checks.

| Setting | Table I | Table II |
| --- | --- | --- |
| Initialization | Complex Gaussian matrix and polar orthonormalization. Later trials can reuse a candidate found in the same run. | The same initialization in the cyclic +1 basis. |
| Optimizer | PyTorch L-BFGS, strong-Wolfe line search, initial learning rate 0.8, history 50, gradient and change tolerances both 1e-12. | Same. |
| Feasibility | 8 starts, at most 100 iterations each. | 12 starts of 110 iterations. Failed cases receive 36 starts of 180 iterations if the residual is below 0.2, otherwise 24 starts of 150 iterations. |
| Lower and upper endpoints | Each direction uses 8 starts of 100 iterations and KL weight 800. On failure use 16 starts of 140 iterations at twice the weight. | Each direction uses 12 starts of 140 iterations and KL weight 1000. On failure use 24 starts of 200 iterations at twice the weight. |
| Interior probes | 21 targets between the computed endpoints. Each target uses 5 starts of 100 iterations, then up to 12 starts of 140 iterations if needed. | 7 or 9 targets, as in the source batch. Each target uses 6 starts of 120 iterations, then up to 18 starts of 200 iterations if needed. |
| Acceptance | Squared Frobenius KL residual at most 1e-7 and Gram Frobenius error at most 1e-8. Interior target tolerance in squared units is `max(0.002, 0.01 * max(1, width))`. | Same. |

The I–II retry weight for interior targets is 1.5 times the base weight. Each row JSON records the seed. For II, the per-tuple seed is `batch_seed * 1000 + 100 * tuple_size + zero_based_index`. The tuples and seeds are listed in the [configuration directory](../configs/README.md). For the broader random populations and the small batches from which representative rows were drawn, see the original batch data and commands for [Table I](table_I/README.md) and [Table II](table_II/README.md). Sampling those populations is a separate, longer calculation.

For III–IV, the initial endpoint search uses the polar Stiefel map and the original numqi objectives `10 * KL + s` and `10 * KL - s`. The implementation imposes the selected symmetry through the basis or rank allocation. The soft-symmetry weight is zero. Each direction on each nonfixed branch uses two independent uniform starts, L-BFGS-B with line search, tolerance 1e-15 and a limit of 125 iterations per start. The fixed branches are evaluated directly. Seeds come from SHA-256 of the row, mode, allocation and direction. The restart index and base seed appear in the trial JSON.

The refinement follows an initial candidate with maximum KL entry at most 0.14. It uses the signed score, Lagrange multipliers and quadratic penalties of 100, 500, 2500, 12500 and 62500. Each stage uses L-BFGS-B with at most 150 iterations, `ftol=1e-15`, `gtol=8e-10` and history 12. A Newton correction restores the matrix equations when the remaining maximum residual is below 0.03. Every accepted frame must have maximum absolute entry at most 2e-8 in each of the Gram, scalar-compression and applicable symmetry residuals. Both raw and refined trials appear in the logs. [Original models](../codes/jhrv.py) · [Seeded search](search_families.py) · [Endpoint refinement](extrema.py)

The historical unrestricted five-qubit rank-three two-body ZZ run returned only values near zero. That row therefore also receives an independent search on the fixed geometric grid `1/16, 1/8, 1/4, 1/2, 1` in squared units. It uses 16 uniform starts per target, base seed 155907, the original target loss, tolerance 1e-15 and at most 2200 iterations. Feasible projections and free maximizations follow these starts. The final endpoint and the decimal 0.22 are both absent from this input grid. The separate [single-target experiment](table_IV/run_original_5_3_r2.py) uses 50 random starts to answer the narrower question of whether the original model can hit 0.22 when it is specified as a target. [Single-target results](table_IV/results/5_3_r2/original_search/run.json)

For a nondegenerate interval, seven interior targets are interpolated between the measured endpoints. L-BFGS-B and Newton corrections use random starts or compatible candidates from the current run. A near miss can receive up to 200 trust-region least-squares evaluations, with gradient, step and cost tolerances of 1e-14. The maximum absolute squared-score error allowed is 2e-6. The final check applies Pauli operators through computational-basis permutations and phases, independently of the optimization matrices. It also checks the symmetry generators. A witness discovered with stronger symmetry can enter another column once it passes that column's checks. [Interior search and frame verification](render_search.py)

If a target is missed after testing all eligible sectors, the search can try 16 additional initializations per sector, alternating fresh random frames with perturbations of nearby frames at scales 0.05 and 0.35. These retries matter for the five-qubit mixed-error family. The PyPI reference run hit all 35 interior targets for Table III and all 147 for Table IV. Separate runs with a Conda build agreed at manuscript precision. Small differences in unrounded extrema or individual successful starts are expected across numerical libraries.

## Reading the output

- `table.md` gives scalar norms. `table.csv` in I–II lists the achieved squared scores and target hits.
- In III–IV, `table.csv` gives the search on each mode's own branches. `cells.csv` gives the final ranges after testing all the row's witnesses for each applicable symmetry. Each endpoint has a file and array key.
- For III–IV, each mode has a JSON log and a NumPy archive of the accepted frames. In the row directory, `grid.json` records the seven final interior probes and `interior.npz` holds additional accepted frames. “No accepted frame” records the outcome of the finite search. A sampled range alone gives no global optimality or interval-filling proof.
- In Table IV, the five-qubit, rank-two, distance-two cyclic-projector search gives a squared score near 0.65108474. The revision manuscript printed 0.64. The observed squared score rounds to **0.65**. The unrestricted rank-three two-body ZZ run reaches a squared score near 0.22222222, which rounds to **0.22**. The [separate exact construction](table_IV/note_asym52_K3_interval.tex) attains every value through 2/9 in squared units.
- The archived population paragraph for Table II counts 567 and 511 cases as singletons. Checking both endpoint residuals leaves 458 and 448 narrow cases. The remaining 109 and 63 fail the endpoint test. The eight printed example rows are reported separately. [Counts from the original batches](table_II/results/sample_counts.csv)
