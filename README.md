# Variance Geometry of Exact Pauli-Detecting Codes

Code and data for *Variance Geometry of Exact Pauli-Detecting Codes: Continuous Landscapes Beyond Stabilizers*. Table and appendix labels refer to the revised manuscript.

## Reproduce a result

Each of the 29 rows in Tables I–IV has a [JSON search configuration](configs/README.md). The four result tables link directly to the configuration used for each row. A row's input specifies the Pauli operators, code rank, symmetry modes, seeds, optimizer budgets, grid and numerical tolerances.

For example, to search the five-qubit rank-three two-body ZZ row from fresh initializations, run the following from the repository root with Python 3.13 on a CPU.

```bash
python -m pip install -r tables/search-requirements.txt
python reproduce_tables.py --config configs/IV/r2_n5_K3_dasym.json --jobs 4 --out one_row
```

The computed table, diagnostics and a copy of the input are written under `one_row/IV/`. The unrestricted search reaches a squared signature of approximately 0.22222222, or 0.471405 in the norm units used in Table IV. The same command accepts the JSON configuration saved next to a result.

## Generate all four tables

```bash
python reproduce_tables.py --jobs 4 --out reproduced
```

The command searches from random initializations, estimates endpoints and tests intermediate targets. Each table is written to its own directory as Markdown and CSV, together with the search diagnostics. The full command uses only the input Pauli tuples, code ranks, symmetry definitions and numerical settings. Use `--tables III` for a shorter first run.

Add `--include-batches` to regenerate the larger random populations discussed around Tables I and II.

[Numerical settings and result provenance](tables/FROM_SCRATCH.md) · [Table I](tables/from_scratch/I/table.md) · [Table II](tables/from_scratch/II/table.md) · [Table III](tables/from_scratch/III/table.md) · [Table IV](tables/from_scratch/IV/table.md)

- [Original search scripts](codes/README.md) are the authors' working Python programs for Tables I–IV, including the numqi Stiefel searches for Tables III and IV.
- [Table results and independent checks](tables/README.md) cover the three-, four- and five-qubit examples in Appendices D and E. The later SciPy searches, archived codewords and analytic constructions for Tables III and IV are documented there.
- [Eight-qubit codes](numerics_823/README.md) and [nine-qubit codes](numerics_923/README.md) support the distance-three results in Appendix F.

## Citation

```bibtex
@misc{gupta2026variancegeometry,
  title         = {Variance Geometry of Exact {Pauli}-Detecting Codes: Continuous Landscapes Beyond Stabilizers},
  author        = {Arunaday Gupta and Baisong Sun and Xi He and Bei Zeng},
  year          = {2026},
  eprint        = {2604.21800},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2604.21800},
  url           = {https://arxiv.org/abs/2604.21800}
}
```
