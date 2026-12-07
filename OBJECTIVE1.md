# Objective 1 · Codon robustness reanalysis

The five archive parts contain 115 files, including analysis scripts, result tables, figures, and reports for Tasks 0–11. The original FoldX inputs are already tracked in this repository and are referenced by the reproducibility instructions inside the archive.

Download all five `Objective1-reanalysis.tar.gz.part-*` files and `SHA256SUMS.txt` into one directory, then run:

```sh
cat Objective1-reanalysis.tar.gz.part-* > Objective1-reanalysis.tar.gz
shasum -a 256 -c SHA256SUMS.txt
tar -xzf Objective1-reanalysis.tar.gz
```

Start with `objective1/README.md` for the report index, input provenance, and reproduction commands.
