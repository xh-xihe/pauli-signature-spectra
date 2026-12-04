# Original search scripts

These seven Python files come from the authors' working `codes/` directory. The four `stifiel_*.py` scripts include English translations of comments, docstrings and diagnostic messages. The cyclic random scan saves to the current directory by default. Run the commands below from the repository root. The three-qubit random scans require NumPy and PyTorch. The Stiefel scans use numqi, PyTorch, NumPy and SciPy. The four `stifiel_*.py` scripts also import Matplotlib.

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

The five-qubit mixed-error search uses 55 distinct nonidentity operators. Each ordered XZ placement appears once. The rank-three two-body ZZ search uses 25 distinct operators.

The [table directory](../tables/README.md) holds the archived data, later searches and frame checks. The rank-three interval also has a [separate analytic construction](../tables/table_IV/verify_asym52_K3_family.py).
