# Codon_Usage
This is for Ragsdale Lab's Codon Usage Project Fall 2025

## Gene table cleaning and FoldX gene selection

Run from the repository root (standard-library Python only):

```bash
python3 clean_genes_info.py      # genes_info.csv.gz -> data/genes_info_clean.csv.gz
python3 select_foldx_genes.py    # -> data/foldx_gene_selection.csv (queries the PDBe API)
```

- `data/genes_info_clean.csv.gz`: `genes_info.csv.gz` with 312 rows removed whose CDS fails basic checks (length not a multiple of 3, no ATG start, no terminal stop, internal stop, or non-ACGT bases). 15,855 genes remain; all 77 columns are kept.
- `data/genes_info_excluded.csv`: the 312 removed genes and the reason(s) for each.
- `data/foldx_gene_selection.csv`: 189 genes proposed for FoldX. Candidates have an X-ray or cryo-EM structure, 50-500 residues, and no membrane GO terms. They are split into tertiles of median TPM across tissues (low < 5.87, mid 5.87-25.93, high > 25.93). 60 per tertile are drawn at random (seed 42) among genes whose best PDBe/SIFTS chain covers at least 80% of the UniProt sequence at 3.0 Å resolution or better, taking single-polypeptide entries first. Nine of the earlier ten genes are added and labelled `existing_ours` (POLR2A is absent from `genes_info`). The `reason` column marks sampled and existing genes; keep the existing genes out of the tertile comparison because they were not randomly sampled.
- `data/foldx_half_A.csv`, `data/foldx_half_B.csv`: the 180 sampled genes split into two FoldX batches of 90 (column `foldx_half` in `data/foldx_gene_selection.csv`). Each half has 30 genes per expression tertile. Within each tertile, genes go from longest to shortest to whichever half has fewer residues so far, so both halves have about 26,400 residues and about 201,000 single-nucleotide-reachable missense mutations in structure-covered positions. The earlier genes already have FoldX tables and are not assigned a half.

## Full FoldX run and codon analysis

- `build_gene_list.py` -> `data/foldx_all_genes.csv`: every gene that passes the CDS cleaning and has an X-ray or cryo-EM structure in PDBe, 50-500 aa (4,359 genes, best chain per gene, membrane GO term and median/max TPM as columns, `batch_order` a random order with seed 2026).
- `chtc/foldx_full/`: the automated CHTC run (pilot, then 9 batches of 500 genes; each batch starts only if the previous check passes). RepairPDB x3, then BuildModel with 3 runs, for every missense mutation reachable by one nucleotide change at residues in the structure. See its README for setup, the automatic fixes and the stop rules.
- `analyze_foldx_results.py`: for each gene with FoldX results, scores the real CDS with the merged.py score (mutation-rate-weighted mean effect of new missense mutations, 96-context rates from `codon_recoding/mutation_rate_methylation_bins.txt`) using FoldX ddG as the effect, and compares it with 1,000 null sequences (`--null shuffle`: the gene's own codons permuted among same-amino-acid positions; `--null recode`: a different random synonym at every codon).

```bash
python analyze_foldx_results.py --results chtc/foldx_full/results               # shuffle null
python analyze_foldx_results.py --results chtc/foldx_full/results --null recode
```

`chtc/foldx_full/results/` holds the per-gene tables (`codon_vs_ddg_<null>.csv`: percentile and z-score per gene for mean ddG, pos_sq and share over 1 kcal/mol) and summaries for batches 1-5 (2,390 genes). The per-mutation FoldX results are in `chtc/foldx_full/results/ddg/`: `ddg_batch_<k>.csv.gz`, one row per mutation (`uniprot`, `mutation` in UniProt numbering, `uniprot_position`, `structure_position`, `wt_aa`, `mut_aa`, `ddg`, `sd` in kcal/mol, positive = destabilising; mean and SD over 3 BuildModel runs), and `structures.csv`, the structure and chain used for each gene. Batches 1-5: 2,390 genes, 3,780,817 mutations. Made with `chtc/foldx_full/export_ddg.py`; rerun it on CHTC after later batches. The raw FoldX output files (`Average_`, `Dif_`, `Raw_` fxout per chunk) stay on CHTC.

### Mutation-rate lookup fix (2026-11-30)

`codon_recoding/mutation_rate_methylation_bins.txt` is strand-collapsed: it lists only changes at A and C (96 rows). The `load_mut96_weights` functions looked rates up by the base as written, so every change at a G or T found no rate and was silently dropped (half of all changes). They now also store each rate under its reverse complement (e.g. AGT G>A = ACT C>T), so all 192 context-specific changes have a rate. Fixed in `analyze_foldx_results.py`, `calculate_score.py`, `calculate score.py`, `calculate_score_grantham.py`, `calculate_score_pmbec.py` and `merged_calculate_score.py`; results made with the old lookup (including the Grantham, PMBEC and BLOSUM ones) should be rerun. The FoldX results in `chtc/foldx_full/results/` use the corrected lookup: median natural-sequence rank 63.7 against codon shuffles and 83.9 against forced recodings (2,390 genes).
