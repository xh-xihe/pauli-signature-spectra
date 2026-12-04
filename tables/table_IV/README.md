# Table IV

Run `python reproduce_tables.py --tables IV --out reproduced` from the repository root to search all fourteen rows from random numqi Stiefel starts. The output identifies the endpoint witnesses and the outcomes of the interior probes. [Fresh reference run](../from_scratch/IV/table.md) · [Parameters](../FROM_SCRATCH.md)

The [fourteen-row table](results/table.md) reports the scalar norm for all five symmetry conditions. Each of the 70 entries has a [comparison with the manuscript](results/cells.csv) in squared units, including the NPZ keys of its lowest and highest accepted frames. Forty-six cells yielded witnesses and 24 searches found no feasible frame. All 214 scheduled target checks in the nonempty cells passed. The numerical maxima and unsuccessful searches are finite-search findings.

### Five qubits and rank three with the two-body Z family

The row `5_3_r2` uses the 15 one-body Paulis and ten distinct two-body ZZ Paulis. On the explicit family the squared score is

$$s=(\cos^2(2\xi)+\cos^2(2\eta))/9.$$

Taking equal angles gives every squared score from 0 to 2/9. At zero angles the scalar norm is exactly $\sqrt{2}/3$ (approximately 0.471405). The manuscript prints the rounded squared endpoint 0.22. A scan reporting only zero misses positive feasible codes. The symbolic proof establishes attainability of this interval. A global upper bound of 2/9 for all unrestricted codes remains open.

[Derivation](note_asym52_K3_interval.tex) · [Symbolic verification](verify_asym52_K3_family.py) · [Row data](results/5_3_r2)

### Five qubits and rank two with one-body errors

For the cyclic-projector column of `5_2_d2`, the manuscript prints a squared upper endpoint of 0.64. The independently validated frame in cyclic allocation (0,0,1,1,0) has $s=0.6510847396255$ and $\lambda^*=0.806898221355$. Its largest single-entry errors in normalization, scalar compression and cyclic projector symmetry are each below 2e-16. The extension scan accepted all 36 squared-score targets from zero through this witness, including 0.64, 0.645 and 0.65. At two decimal places the observed squared upper endpoint is **0.65**. The full-sector extrema search and the extension scan provide attainable values, with global optimality open.

[Extension scan and witness key](results/5_2_d2/revised_grid.json) · [Frames for all 36 targets](results/5_2_d2/revised_grid_frames.npz)

### Mixed errors and rounding

The mixed row `5_2_mixed` uses 55 distinct monitored operators. Each ordered two-site placement of X and Z appears once. The largest observed squared score was 1.25 in each of the five columns. Counting the same two-site Pauli twice changes the signature norm.

For `5_2_r3` both cyclic columns reached a squared score of 0.50289603 (norm 0.709152). This rounds to 0.50 at the manuscript's two-decimal precision. The CSV retains the higher-precision value.

[Results by sector](results/sectors.csv) · [Reproduction and verification commands](../README.md)
