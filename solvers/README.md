# Search solvers

The table entry point is `python reproduce_tables.py --config <file> --out <directory>`. It selects the solver and supplies the search settings from the [configuration index](../configs/README.md). To run an individual solver directly, install the [search dependencies](../tables/search-requirements.txt) and run the commands from the repository root.

| Solver | Input and output |
| --- | --- |
| [sample_unrestricted_tuples.py](sample_unrestricted_tuples.py) | Samples Pauli tuples for Table I and records feasibility, endpoint estimates and grid hits in JSON. |
| [sample_cyclic_tuples.py](sample_cyclic_tuples.py) | Samples three-qubit Pauli tuples for Table II with codewords in the cyclic +1 eigenspace. |
| [search_symmetry_sectors.py](search_symmetry_sectors.py) | Builds the operator families and Stiefel models for Tables III and IV. Its commands support named families, individual rows and symmetry sectors. |
| [scan_stiefel_targets.py](scan_stiefel_targets.py) | Optimizes unrestricted or cyclic +1 codewords at specified squared scores, or on an equally spaced grid. |

## Prescribed target

For the five-qubit, rank-three example, the 25 monitored operators comprise 15 single-site Paulis and ten two-site ZZ products. To search at the squared score 0.22 using the stored seed and 50 restarts, run

```bash
python reproduce_tables.py --config configs/target_checks/IV_r2_n5_K3_s022.json --out target_check
```

The [reference run](../tables/table_IV/results/5_3_r2/fixed_target/run.json) records the achieved score, compression residual and target error for every restart. The `selected` array in [frame.npz](../tables/table_IV/results/5_3_r2/fixed_target/frame.npz) contains the codewords of the feasible restart with the smallest target loss, one codeword per column. A hit requires a squared compression residual below 1e-12 and an absolute squared-score error at most 2e-6. The optimizer can stop before the restart budget is exhausted when its total loss falls below 1e-14.

## Other target grids

For example, to scan single-site errors on five qubits with rank two and cyclic +1 symmetry, run

```bash
python solvers/scan_stiefel_targets.py --qubits 5 --rank 2 --mode cyclic_basis --max-s 1.5 --grid-points 100 --restarts 50 --outdir cyclic_grid
```

Use `--rank 3` for rank three, `--target-s 0.6 1.0` to include those squared scores, or `--zz-order 2` for the two-body Z family. The seed for target index `i` is the base seed plus `i`, starting at zero. The summary in `grid.csv` includes missed targets. Each target has a restart log and a NumPy archive containing the selected frame when a feasible restart was found. Add `--plot` to save the target-loss curve.
