# Table III

Run `python reproduce_tables.py --tables III --out reproduced` from the repository root to estimate endpoints from random numqi Stiefel starts for all twelve cells, then probe intermediate values. [Fresh reference run](../from_scratch/III/table.md)

Each of the four three-qubit families was searched without symmetry, in the cyclic +1 sector, and over all six rank allocations of a cyclic-invariant rank-two projector. The files distinguish a successful target, an unsuccessful search and the observed extrema. The two cyclic columns are recorded separately to allow direct comparison.

| Family | Unrestricted scalar norm | Cyclic +1 scalar norm | Cyclic projector scalar norm |
| --- | --- | --- | --- |
| E1 | [0, 1] | [0, 1/sqrt(3)] | [0, 1/sqrt(3)] |
| E2 | [0, sqrt(3)] | sqrt(3) | sqrt(3) |
| E3 | [0, sqrt(2)] | No feasible frame found | No feasible frame found |
| E4 | 0 | 0 | 0 |

These are the manuscript values to the precision of the numerical replay. For E1, the nontrivial mixed allocations (1,0,1), (1,1,0) and (0,1,1) also yielded zero. For E2 through E4, the searches found no additional projector-level scalar values. The finite searches support a numerical comparison of the two symmetry conditions.

[All cells in squared units](results/cells.csv) · [Results by cyclic allocation](results/sectors.csv) · [Reproduction and verification commands](../README.md)
