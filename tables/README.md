# Numerical tables for Pauli signature spectra

Tables I–III contain three-qubit examples from Appendix D. Table IV contains four- and five-qubit examples from Appendix E. The manuscript reports the scalar norm $\lambda^*$. Stored search targets and most numerical outputs use its square $s=(\lambda^*)^2$.

For the complete random-start workflow, use `python reproduce_tables.py --jobs 4 --out reproduced` from the repository root. [Parameters and commands](FROM_SCRATCH.md) · [Reference runs](from_scratch)

The authors' [original search scripts](../codes/README.md) are under `codes/`. For Tables III and IV, `reproduce.py` and `extrema.py` in this directory are later, independent SciPy implementations. Their result files record the starts and methods used in those runs. In particular, the nine target witnesses in the unrestricted `5_3_r2` grid come from the analytic family.

| Table | Data and code |
| --- | --- |
| I | [Unrestricted random tuples, fixed examples and 1,002-tuple counts](table_I/README.md) |
| II | [Cyclic +1 random tuples, eight examples and 2,000-tuple counts](table_II/README.md) |
| III | [Four cyclic-stable families and all cyclic rank allocations](table_III/README.md) |
| IV | [Fourteen rows and five symmetry conditions](table_IV/README.md) |

## Verify the archived results

From the repository root, use Python 3.12 to run the commands below. The recorded environment used NumPy 1.26.4, SciPy 1.13.1, SymPy 1.14.0, threadpoolctl 3.5.0 and CPU PyTorch 2.11.0. PyTorch is needed for the random scans in Tables I and II. Use ordinary Python with assertions enabled for the symbolic checks.

```bash
python -m pip install -r tables/requirements.txt
python tables/index_archives.py
python tables/table_II/verify.py
python tables/verify_frames.py III
python tables/verify_frames.py IV
python tables/table_IV/verify_asym52_K3_family.py
```

The frame verifier independently applies each Pauli word to computational-basis indices. It re-evaluates normalization, every scalar compression, the score, and the applicable symmetry generators. For cyclic searches it also checks each saved allocation. It regenerates the Markdown tables and CSV summaries directly from the frames. All allocated-sector attempts appear in the trial files, including unsuccessful attempts.

## Repeat the searches

Tables I and II have batch commands in their own directories. To replay Tables III and IV from fresh optimization, run the commands below in order. These commands update the local result files. The expanded search on the five-qubit rank-two distance-two row uses 16 independent feasibility starts per sector.

The original random-scan JSON files retain their historical diagnostics. When rerunning Tables I and II, the released scripts also reject final frames whose Gram matrix differs from the identity by more than 1e-8 in Frobenius norm.

```bash
python tables/reproduce.py III
python tables/extrema.py III
python tables/verify_frames.py III
python tables/reproduce.py IV
python tables/extrema.py IV
python tables/extrema.py IV --row 5_2_d2 --restarts 16
python tables/check_522.py
python tables/verify_frames.py IV
```

`cases.py` defines the error families and specifies the fixed-target grids. `reproduce.py` searches for physical frames at those targets. The tables use nine equally spaced targets per nondegenerate interval and one target per singleton. The two-body Z rank-three interval and the PI lower endpoint for rank two use the more precise values from the explicit constructions. For modes with no prescribed score the search minimizes feasibility residuals directly. Physical frames from explicit constructions or another symmetry mode are independently checked before reuse.

`extrema.py` minimizes and maximizes the squared score without a target value. It uses both independently seeded feasible frames and previously recovered frames for initialization. The runs cover every admissible cyclic or permutation rank allocation. For a sector yielding no feasible frame, the archive records the failed attempts. Each optimization uses a single BLAS thread. Platform and library differences may change individual optimizer paths.

Each accepted numerical witness has maximum absolute matrix-entry errors at most 2e-8 for orthonormality, scalar compression and the required symmetry. Targeted trials also require absolute squared-score error at most 2e-6. Each targeted trial records its requested score and the score measured from its codewords. The reported ranges give finite numerical evidence. Analytic coverage is identified where an explicit construction is available.

For each Table III or IV row, `trials.json` and `frames.npz` store the target search. `extrema.json` and `extrema_frames.npz` store the free extrema search. An entry such as `extrema_frames/v0007` refers to the array `v0007` in that row's `extrema_frames.npz`. Its columns are computational-basis codewords. The [Table III sector index](table_III/results/sectors.csv) and [Table IV sector index](table_IV/results/sectors.csv) report the finite-search outcomes for each allocation.
