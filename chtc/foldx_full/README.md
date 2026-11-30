# Automated FoldX run: pilot, then all 4,359 genes

One HTCondor DAG runs everything:

```
PILOT -> CHECK_PILOT -> BATCH_1 -> CHECK_1 -> BATCH_2 -> CHECK_2 -> ... -> BATCH_9 -> CHECK_9
```

- **PILOT**: 3 genes (S100A3 101 aa, NT5C3B 300 aa, PTGIS 500 aa), 100 random mutations each.
- **CHECK_PILOT**: every pilot job finished, ΔΔG values look sane, FoldX timing measured. It fits
  CPU seconds per mutation against structure size, writes `plan.json` (the chunk size for each gene
  so a job takes about `TARGET_JOB_HOURS`), and estimates the full run's CPU hours.
- **BATCH_k**: the next 500 genes in `batch_order` (a random order, so each batch is a random subset).
  Its PRE script downloads and cleans each structure, writes the mutation lists and the batch DAG.
- **CHECK_k**: collects the batch into `genes/<uniprot>/ddg.csv`, counts failures, checks ΔΔG values,
  and refits the timing on everything measured so far, so later batches get better chunk sizes.

If a check finds a problem, the chain **stops** and writes `reports/check_<stage>.txt`. Fix the
problem, then run `condor_submit_dag top.dag` again: DAGMan resumes from the stopped check
(it uses the rescue file automatically), without redoing finished work.

## What it fixes by itself

| Problem | Automatic fix |
|---|---|
| A job fails (no FoldX output, node crash) | Resubmitted, up to `MAX_RETRIES` (3) times |
| A job runs out of memory | Released from hold with 1.5× the memory it used |
| A job is held for another reason (e.g. FoldX produced no output file) | Removed after 10 min, then retried; failed jobs still return their FoldX log in `results/` or `repaired/` |
| A job runs far too long | Removed after 6 h, then retried |
| A residue in the structure has no complete backbone (e.g. only its sulfur atom modelled) | Dropped from the structure before FoldX, so no mutation is placed there |
| A gene's repair fails | Its BuildModel jobs are skipped; the gene is counted as failed |
| Best structure is a fusion/chimera, or doesn't line up with UniProt | Tries the gene's next-best structures (up to 5); removes fusion partners and tags; renumbers chains with insertion codes |
| Gene has no usable structure (e.g. only a short peptide solved) | Skipped and listed in `batches/batch_<k>_skipped.csv` |

## When it stops

| Check | Stops if |
|---|---|
| Pilot | any pilot job missing, ΔΔG values odd, timing missing, or the full run would exceed `MAX_TOTAL_CPU_HOURS` (400,000) |
| Batch | more than 10% of genes had no usable structure, more than 5% of genes or 5% of chunks failed after retries, or the batch's ΔΔG values look odd (median outside −1 to 5 kcal/mol, many beyond ±50, or nearly all identical) |

All limits are in `config.py`.

## Setup

On the Mac, from the project root (already done once; rerun only if `data/foldx_all_genes.csv` changes):

```bash
python3 chtc/foldx_full/make_inputs.py
scp -r chtc/foldx_full yyang784@ap2001.chtc.wisc.edu:~/foldx_full
```

On ap2001:

```bash
cd ~/foldx_full
cp ~/foldx_container/foldx.sif .
python3 setup.py                 # prepares the pilot and writes top.dag; submits nothing
condor_submit_dag top.dag        # starts the whole chain
```

## Watching it

```bash
cd ~/foldx_full
python3 status.py                # check history, timing plan, per-batch progress
condor_q -dag -nobatch | tail    # live jobs
cat reports/check_pilot.txt      # after the pilot finishes
```

To pause everything: `condor_hold -constraint 'JobUniverse == 7'` holds the DAGMan jobs (nothing new is
submitted). `condor_release` the same way resumes. `condor_rm <top DAGMan job id>` stops the chain; resubmitting
`top.dag` resumes it.

## Outputs

- `genes/<uniprot>/ddg.csv`: one row per mutation: `mutation` (UniProt numbering, e.g. `L45P`),
  `uniprot_position`, `structure_position`, `wt_aa`, `mut_aa`, `ddg` and `sd` (kcal/mol, mean and SD over
  `--numberOfRuns` models).
- `genes/<uniprot>/gene.json`: the structure actually used (may be a fallback), residues kept/removed,
  numbering offsets, identity to UniProt, number of mutations and chunks.
- `batches/batch_<k>_skipped.csv`: genes with no usable structure, with every structure tried.
- `reports/`: one report per check, plus `summary.txt`.
- `genes/<uniprot>/results/chunk_*.tar.gz`: raw FoldX outputs.

## Before submitting

- **FoldX expiry**: the container's FoldX build is `foldx_20270131`, which stops working after
  31 January 2027. The run must finish before then, or the container needs a newer FoldX build.
- **Settings**: `NUMBER_OF_RUNS = 3`, as in the earlier runs. Check that it matches Jiarui's settings
  (pull request #2) so the two sets of ΔΔG values can be combined.
- **Container size**: `setup.py` warns if `foldx.sif` is over 100 MB. CHTC asks that large files sent
  with many jobs go through `/staging`; if so, move it there and point `FOLDX_SIF` in `config.py` at it.
- **Cofactors**: structures keep only the protein chain (no heme, metals or ligands), same as the
  earlier runs.
- **Disk**: about 0.2 MB per gene plus results; well within the 100 GB quota. Downloads are deleted
  once the chain is extracted.

## Tested

Before upload, on the Mac (without HTCondor): pilot and batch preparation on 300 real genes
(289 prepared, 11 skipped, 9 of them because only short peptides are solved), and the pilot and batch
checks on simulated FoldX outputs and HTCondor logs: continue on clean results and on 2/55 failed
genes, stop on a failed pilot gene and on 24% failed genes. DAGMan itself was not run.
