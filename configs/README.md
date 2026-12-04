# Search configurations

The same entry point runs one configuration or a full table. The search reads the Pauli words, numerical settings and symmetry modes from the JSON files in this directory. It writes a copy of the input used for each result.

| Table | Inputs | Saved results |
| --- | --- | --- |
| I | [3 unrestricted tuples](I) | [Table and per-row configurations](../tables/from_scratch/I/table.md) |
| II | [8 cyclic +1 tuples](II) | [Table and per-row configurations](../tables/from_scratch/II/table.md) |
| III | [4 named families](III) | [12 symmetry cells](../tables/from_scratch/III/table.md) |
| IV | [14 combinations of rank and error family](IV) | [70 symmetry cells](../tables/from_scratch/IV/table.md) |

The [five random-population configurations](populations) also work with `--config`. Their fields give the batch seed, tuple sizes, sample count per size and grid size. For example, `python reproduce_tables.py --config configs/populations/II_m5_3.json --out small_batch` regenerates the small three-tuple cyclic batch. [Original Table I batch](../tables/table_I/results) · [Original Table II batches](../tables/table_II/results)

The separate [fixed-target configuration](target_checks/IV_r2_n5_K3_s022.json) asks the original rank-three unrestricted solver to find a code at the specified squared score 0.22. The [main row configuration](IV/r2_n5_K3_dasym.json) estimates its extrema from random starts and a geometric discovery grid.

In every file, `n` is the number of qubits, `k` is the code rank, and `paulis` gives the ordered monitored tuple. The grid size includes both endpoints. The endpoints used to form this grid are estimated during the run. `modes` selects the symmetry conditions for the row.

For I–II, `optimizer` sets the PyTorch L-BFGS learning rate, history length and tolerances. Each pair in `stages` means **[restart count, maximum iterations per start]**. The seed is the actual per-tuple seed. The result row JSON has a `config` field pointing to its companion file.

For III–IV, `endpoint_restarts` and `endpoint_maxiter` apply to each direction of each nonfixed symmetry branch. `seed_offset` shifts the deterministic endpoint seeds. Each mode log records its individual trial seeds, allocations, residuals and frame keys. The row's `config.json` applies to every mode listed in the file. Replaying all modes in one row also allows a witness from a stricter symmetry to be checked against a looser symmetry.

The optional `extra_search` block specifies an additional discovery grid, its random seed, restart count and iteration limit. It is used on the unrestricted five-qubit rank-three two-body ZZ row. `validation` supplies the matrix-entry and squared-score tolerances for the family scans. Fixed choices in each protocol, including initialization, refinement stages and retry rules, are documented with their implementation. [Numerical protocols](../tables/FROM_SCRATCH.md)

To run your own variation, copy a configuration, change the desired inputs and use a new output directory.

```bash
python reproduce_tables.py --config configs/III/E1_n3.json --out replay_e1
python reproduce_tables.py --config replay_e1/III/E1_n3/config.json --out replay_e1_again
```
