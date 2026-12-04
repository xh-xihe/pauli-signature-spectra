# Table I

Run `python reproduce_tables.py --tables I --out reproduced` from the repository root to generate the three printed examples from their Pauli tuples. [Fresh reference run](../from_scratch/I/table.md)

The three Pauli tuples are in manuscript order. Each has 21 target values in the squared signature `s = (lambda*)^2`. The fixed-tuple replay attained all 63 targets. The largest squared scores for the three rows were 1.000000, 2.000000 and 2.999436. The smallest were below 3e-14. These are numerical endpoint estimates.

- [Representative rows and seeds](results/representatives.csv)
- [Full fixed-tuple replay with target scores and residuals](results/representatives.json)
- [Counts by tuple size and squared upper endpoint](results/sample_counts.csv)
- [Original 1,002-tuple batch](results/random_n3_unrestricted_tableI_m678_1002samples_grid21_seed20260420.json)

The 1,002-tuple batch supplies the surrounding paragraph's counts of 138, 755 and 109. The three table rows have a separate fixed-tuple replay with fresh seeds.

In the original batch, 1,001 tuples passed every interior and endpoint grid target. The tuple `IIY ZIY IXX YYX YXY IXZ YIX YIZ` passed 12 of 21. Its two estimated endpoints passed the KL test and contribute to the endpoint counts above.

Run the following from the repository root. The first command replays the table and the second reconstructs the aggregate batch.

```bash
python tables/table_I/rescan.py --output table_I_replay.json
python tables/table_I/random_n3_pauli_lambda_scan.py --n 3 --K 2 --sizes 6 7 8 --sets-per-size 334 --grid-points 21 --seed 20260420 --output table_I_batch.json
```
