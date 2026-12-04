# Table II

Run `python reproduce_tables.py --tables II --out reproduced` from the repository root to search all eight printed tuples. [Fresh reference run](../from_scratch/II/table.md)

The [row index](results/representatives.csv) maps all eight printed Pauli tuples to the source file and zero-based record number. It gives the squared endpoint estimates, endpoint residuals and target hits. The two full batches contain 1,000 tuples each. Five of the eight table examples come from separate small batches.

The [batch recount](results/sample_counts.csv) uses the archived KL squared-residual threshold of 1e-7. Widths at or below 1e-3 in squared units count as narrow only when both endpoints pass. The scan found 458 and 448 endpoint-qualified narrow cases at tuple sizes five and six, respectively. Another 109 and 63 fail the endpoint test. Of these failures, 56 and 25 even have a raw squared width above 1e-3. Failure to find a frame or hit a finite grid target is a numerical outcome. The manuscript gives an analytic derivation for the five-Pauli example with scalar spectrum {0,1}.

Run the following from the repository root to verify the counts and the six-Pauli example with spectrum [0, sqrt(2)]. The verifier checks the exact code compressions and the anticommutation identities used for its upper bound.

```bash
python tables/table_II/verify.py
python tables/index_archives.py
```

The four numerical batches can also be run from their recorded seeds. Each JSON stores the setup, feasibility flag, feasible endpoint estimates and applicable target residuals. The original batches store scalar diagnostics. They do not archive the candidate frames.

```bash
python tables/table_II/random_n3_cyclic_plus1_scan.py --sizes 5 --sets-per-size 1000 --seed 20260420 --grid-points 9 --output table_II_m5.json
python tables/table_II/random_n3_cyclic_plus1_scan.py --sizes 6 --sets-per-size 1000 --seed 20260419 --grid-points 9 --output table_II_m6.json
python tables/table_II/random_n3_cyclic_plus1_scan.py --sizes 5 --sets-per-size 3 --seed 314159 --grid-points 7 --output table_II_m5_small.json
python tables/table_II/random_n3_cyclic_plus1_scan.py --sizes 6 --sets-per-size 10 --seed 314159 --grid-points 7 --output table_II_m6_small.json
```
