# Original search scripts

These seven Python files are preserved as they appear in the authors' working `codes/` directory. Run the commands below from the repository root. The three-qubit random scans require NumPy and PyTorch. The Stiefel scans use numqi, PyTorch, NumPy and SciPy. The four `stifiel_*.py` scripts also import Matplotlib.

| Table | Original entry point | What it searches |
| --- | --- | --- |
| I | [random_n3_pauli_lambda_scan.py](random_n3_pauli_lambda_scan.py) | Random Pauli tuples on three qubits, unrestricted codes. |
| II | [random_n3_cyclic_plus1_scan.py](random_n3_cyclic_plus1_scan.py) | Random Pauli tuples with every codeword in the cyclic +1 sector. |
| III | [jhrv.py](jhrv.py) | The `named-case` command accepts `E1_n3` through `E4_n3`. |
| IV | [jhrv.py](jhrv.py) | The `row` and `paper-table` commands cover unrestricted, cyclic-basis, cyclic-projector, permutation-invariant-basis and permutation-invariant-projector searches. |
| IV | [stifiel_check_pc.py](stifiel_check_pc.py) and [stifiel_cyclic_print.py](stifiel_cyclic_print.py) | Both default to the five-qubit, rank-three unrestricted search with the 15 single-site Paulis and ten two-site ZZ operators. The second script reports achieved squared scores. |
| IV | [stifiel_cyclic_check.py](stifiel_cyclic_check.py) and [stifiel_cyclic_annotate.py](stifiel_cyclic_annotate.py) | These default to single-site errors and cyclic +1 codewords. The ranks are two and three, respectively. |

```bash
python codes/jhrv.py named-case --name E1_n3
python codes/jhrv.py row --n 5 --k 3 --d asym --r 2 --mode unconstrained
python codes/stifiel_check_pc.py
```

The last command scans squared target scores with uniform random initializations. Its default grid brackets 0.22 with 0.212121 and 0.227273. An attained target requires both a small compression residual and agreement of the measured score with the target.

The original scripts retain historical settings. In the five-qubit mixed-error row, `jhrv.py` lists each mixed XZ placement twice (75 entries after dropping identity, 55 distinct operators). This changes the weighting in the squared score. The `stifiel_*.py` scripts and the [revised Table IV results](../tables/table_IV/README.md) count each of the 55 distinct Paulis once. The rank-three two-body ZZ row uses 25 distinct operators in both implementations.

The [table directory](../tables/README.md) holds the archived data, later searches and frame checks. The revised rank-three interval also has a [separate analytic construction](../tables/table_IV/verify_asym52_K3_family.py).
